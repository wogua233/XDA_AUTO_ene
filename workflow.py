import numpy as np
import os
import time
import subprocess
from ase.io import read, write
from ase import Atoms
from tqdm import tqdm

from dense_run.dense_run import run_density_scan, run_production_and_rerun
from analysis_md.analysis_md import summarize_results

# ====================================================
# --- 1. 生成全局排序的组装体超胞 ---
def get_ordered_assembly(unit, mol_config, n_m):
    cell = unit.get_cell()
    n_rep, m_rep = n_m
    assembly = Atoms(pbc=[True, True, False])
    start_idx = 0
    for mol_index, (atoms_per_mol, mol_count_in_unit) in enumerate(mol_config):
        # 这种分子共有多少原子
        total_atom_for_mol = atoms_per_mol * mol_count_in_unit
        type_template = unit[start_idx: start_idx + total_atom_for_mol]
        for i in range(n_rep):
            for j in range(m_rep):
                shifted = type_template.copy()
                shifted.translate(i * cell[0] + j * cell[1])
                assembly += shifted
        start_idx += total_atom_for_mol
    assembly.center(about=(0, 0, 0))
    return assembly

    # for atoms_per_mol, mol_count in mol_config:
    #     total_type_in_unit = atoms_per_mol * mol_count
    #     type_template = unit[start_idx: start_idx + total_type_in_unit]
    #     for i in range(n_rep):
    #         for j in range(m_rep):
    #             shifted = type_template.copy()
    #             shifted.translate(i * cell[0] + j * cell[1])
    #             assembly += shifted
    #     start_idx += total_type_in_unit
    #
    # assembly.center(about=(0, 0, 0))
    # return assembly


# --- 2. 生成足够大的单层石墨烯底座 ---
def get_suitable_hopg(hopg_unit, assembly_r_max, buffer_dist):
    h_cell = hopg_unit.get_cell()
    r_safe = assembly_r_max + buffer_dist
    required_dim = 2 * r_safe

    h_a = np.linalg.norm(h_cell[0])
    h_b = np.linalg.norm(h_cell[1])

    n_h = int(np.ceil(required_dim / h_a))
    m_h = int(np.ceil(required_dim / h_b))

    rep_n = n_h + 2
    rep_m = m_h + 2

    hopg_large = hopg_unit.repeat((rep_n, rep_m, 1))
    hopg_large.center(about=(0, 0, 0))
    return hopg_large


# --- 3. 旋转底物、封装、并计算几何元数据 ---
def rotate_and_encapsulate(assembly_base, hopg_base, angle):
    hopg = hopg_base.copy()
    assembly = assembly_base.copy()

    # A. 旋转石墨烯
    hopg.rotate(angle, 'z', center=(0, 0, 0))

    # B. 垂直对齐 (Z方向)
    z_max_h = np.max(hopg.positions[:, 2])
    z_min_a = np.min(assembly.positions[:, 2])
    shift_z = (z_max_h + 3.5) - z_min_a
    assembly.translate([0, 0, shift_z])

    # C. 计算几何中心与最小包络矩形 (针对分子组装)
    a_pos = assembly.get_positions()
    center_xyz = np.mean(a_pos, axis=0)

    x_min, y_min = np.min(a_pos[:, :2], axis=0)
    x_max, y_max = np.max(a_pos[:, :2], axis=0)
    rect_a = x_max - x_min
    rect_b = y_max - y_min

    # D. 计算正交真空盒尺寸
    h_pos = hopg.positions
    x_limit = np.max(np.abs(h_pos[:, 0]))
    y_limit = np.max(np.abs(h_pos[:, 1]))

    box_lx = 2 * (x_limit + 5.0)
    box_ly = 2 * (y_limit + 5.0)
    box_lz = 50.0

    final_cell = [box_lx, box_ly, box_lz]

    # E. 封装与中心化
    # 强制修正 PDB 原子名：将 symbols 复制到 names 数组中
    for obj in [hopg, assembly]:
        # 确保 symbols 能够正确映射到 PDB 的原子名列
        obj.set_array('atomtypes', obj.get_chemical_symbols())

    hopg_out = hopg.copy()
    hopg_out.set_cell(final_cell)
    hopg_out.center()

    combined = hopg + assembly
    combined.set_cell(final_cell)
    combined.center()

    # 获取 combined 中心化后的组装体新坐标用于输出 info
    # 注意：combined.center() 会整体移动坐标，我们需要重新计算组装体部分的中心
    combined_pos = combined.get_positions()
    # 组装体原子在合并后的索引是从 len(hopg) 开始的
    a_pos_final = combined_pos[len(hopg):]
    center_final = np.mean(a_pos_final, axis=0)

    metadata = {
        'center': center_final,
        'rect_a': rect_a,
        'rect_b': rect_b
    }

    return hopg_out, combined, metadata


def build_structures(PROJECT_LIST, GLOBAL_SETTINGS):
    print("💎 阶段 A: 启动几何建模工作流...")
    if not os.path.exists(GLOBAL_SETTINGS['hopg_pdb']):
        print("❌ 错误: 找不到 HOPG 模板文件")
        return

    hopg_unit = read(GLOBAL_SETTINGS['hopg_pdb'])

    # 提取阈值参数
    L_min = GLOBAL_SETTINGS.get('length_min', 0.0)  # 新增：最小长度下限
    L_max = GLOBAL_SETTINGS.get('length_limit', 100.0)  # 最大长度上限

    for project in PROJECT_LIST:
        p_name = project['name']
        if not os.path.exists(project['unit_pdb']): continue

        unit = read(project['unit_pdb'])
        # 计算 unit cell 的基矢量长度
        u_cell = unit.get_cell()
        len_a = np.linalg.norm(u_cell[0])
        len_b = np.linalg.norm(u_cell[1])

        # 基于上限预估循环范围
        n_limit = int(np.floor(L_max / len_a))
        m_limit = int(np.floor(L_max / len_b))

        print(f"\n📂 处理项目: {p_name}")
        for n in range(1, n_limit + 1):
            for m in range(1, m_limit + 1):
                # 计算当前重复次数下的超胞边长
                current_L_a = n * len_a
                current_L_b = m * len_b

                # --- 核心过滤逻辑 ---
                # 只有当 a, b 两个方向的长度都在 [L_min, L_max] 范围内才生成
                if not (L_min <= current_L_a <= L_max and L_min <= current_L_b <= L_max):
                    continue

                case_dir = os.path.join(p_name, f"case_{n}x{m}")
                assembly_base = get_ordered_assembly(unit, project['mol_config'], (n, m))
                r_max = np.max(np.linalg.norm(assembly_base.positions[:, :2], axis=1))
                hopg_template = get_suitable_hopg(hopg_unit, r_max, GLOBAL_SETTINGS['buffer'])

                for ang in GLOBAL_SETTINGS['scan_angles']:
                    angle_dir = os.path.join(case_dir, f"angle_{ang}")
                    if not os.path.exists(angle_dir): os.makedirs(angle_dir)
                    h_pure, sys_combined, meta = rotate_and_encapsulate(assembly_base, hopg_template, ang)
                    write(os.path.join(angle_dir, "hopg.pdb"), h_pure)
                    write(os.path.join(angle_dir, "system_combined.pdb"), sys_combined)

                    with open(os.path.join(angle_dir, "assembly_info.txt"), "w") as f:
                        f.write(f"Center: {meta['center']}\n")
                        f.write(f"Rect: {meta['rect_a']} x {meta['rect_b']}\n")
                        for i, (atoms_per_mol, mol_count_in_unit) in enumerate(project['mol_config']):
                            total_mols = mol_count_in_unit * n * m
                            f.write(f"num_mol{i + 1}:{total_mols}\n")

    print("\n✅ 阶段 A 完成。所有 PDB 已生成。")

# ====================================================
# ====================================================
# ---  Sobtop 拓扑生成模块 (阶段 B) ---
def run_sobtop_on_all_directories(PROJECT_LIST, GLOBAL_SETTINGS):
    """
    扫描所有生成的目录，批量运行 Sobtop 并处理生成的拓扑文件
    """
    print(f"\n" + "⚙️" * 20)
    print("🚀 启动阶段 B: 批量生成 Sobtop 拓扑文件")

    all_dirs = []
    for project in PROJECT_LIST:
        p_name = project['name']
        if not os.path.exists(p_name): continue
        for case in os.listdir(p_name):
            case_path = os.path.join(p_name, case)
            if os.path.isdir(case_path):
                for angle in os.listdir(case_path):
                    angle_path = os.path.join(case_path, angle)
                    if os.path.isdir(angle_path) and "angle_" in angle:
                        all_dirs.append(angle_path)

    print(f"共发现 {len(all_dirs)} 个目录")
    root_dir = os.getcwd()

    for target_dir in tqdm(all_dirs, desc="Sobtop 批处理进度"):
        abs_target_dir = os.path.abspath(target_dir)
        pdb_path = os.path.join(abs_target_dir, "hopg.pdb")

        if not os.path.exists(pdb_path):
            continue

        # 1. 准备输入文件
        # 注意：Windows下路径建议使用双反斜杠或在字符串前加r防止转义
        itp_path = os.path.join(abs_target_dir, "hopg.itp")
        top_path = os.path.join(abs_target_dir, "hopg.top")
        in_txt_path = os.path.join(abs_target_dir, "sobtop_in.txt")

        input_content = f"1\n6\nC\nca\n0\n4\n{top_path}\n{itp_path}\n0\n"
        with open(in_txt_path, "w") as f:
            f.write(input_content)

        # 2. 运行 Sobtop
        os.chdir(GLOBAL_SETTINGS['sobtop_bin'])
        cmd = f"sobtop.exe {pdb_path} < {in_txt_path} > {os.path.join(abs_target_dir, 'sobtop.log')}"

        try:
            # 运行程序
            subprocess.run(cmd, shell=True, check=True, stderr=subprocess.DEVNULL)

            # --- 增加的细节处理逻辑 ---

            # A. 删除生成的 .top 文件
            if os.path.exists(top_path):
                os.remove(top_path)

            # B. 清洗 .itp 文件内容：删除 [ moleculetype ] 之前的所有内容
            if os.path.exists(itp_path):
                with open(itp_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()

                start_line = -1
                for i, line in enumerate(lines):
                    if "[ moleculetype ]" in line:
                        start_line = i
                        break

                if start_line != -1:
                    # 将从 [ moleculetype ] 开始的内容重新写入
                    with open(itp_path, 'w', encoding='utf-8') as f:
                        f.writelines(lines[start_line:])

            # ------------------------

        except subprocess.CalledProcessError:
            print(f"❌ 目录 {abs_target_dir} 运行失败")
        finally:
            # 清理输入流文件
            if os.path.exists(in_txt_path):
                os.remove(in_txt_path)
            os.chdir(root_dir)


def generate_system_tops(PROJECT_LIST):
    """
    阶段 C: 遍历目录并生成 system.top 文件
    """
    print(f"\n" + "📜" * 20)
    print("🚀 启动阶段 C: 组装全局 system.top 文件")

    # 1. 扫描所有角度目录
    all_dirs = []
    for project in PROJECT_LIST:
        p_name = project['name']
        if not os.path.exists(p_name): continue
        for case in os.listdir(p_name):
            case_path = os.path.join(p_name, case)
            if os.path.isdir(case_path):
                for angle in os.listdir(case_path):
                    angle_path = os.path.join(case_path, angle)
                    if os.path.isdir(angle_path) and "angle_" in angle:
                        all_dirs.append((p_name, angle_path))

    # 2. 遍历并生成
    for p_name, target_dir in tqdm(all_dirs, desc="拓扑组装进度"):
        info_path = os.path.join(target_dir, "assembly_info.txt")
        if not os.path.exists(info_path):
            continue

        # A. 提取项目前缀 (如 BDA_circle -> BDA)
        prefix = p_name.split('_')[0]

        # B. 解析 assembly_info.txt 中的分子数目
        n1, n2 = 0, 0
        with open(info_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                if "num_mol1:" in line:
                    n1 = line.split(':')[1].strip()
                if "num_mol2:" in line:
                    n2 = line.split(':')[1].strip()

        # C. 构造 system.top 内容
        # 注意：这里假设 mol1 始终是 cor，mol2 始终是 [Prefix]
        top_lines = [
            '#include "amber99sb-ildn.ff/forcefield.itp"',
            '#include "hopg.itp"',
            '#include "cor.itp"',
            f'#include "{prefix}.itp"',
            '',
            '[ system ]',
            'hopg_assemble',
            '',
            '[ molecules ]',
            '; Compound        nmols',
            f'hopg  1',
            f'cor  {n1}',
            f'{prefix}  {n2}'
        ]

        # D. 写入文件
        top_path = os.path.join(target_dir, "system.top")
        with open(top_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(top_lines))

    print("\n✅ 阶段 C 完成。所有 system.top 已就绪。")


# --- 生成 ref.gro 文件 ---
def generate_ref_gro(PROJECT_LIST):
    """
    阶段 D: 手动构建标准格式的 ref.gro 文件 (单位: nm)
    """
    print(f"\n" + "📍" * 20)
    print("🚀 启动阶段 D: 生成标准格式 ref.gro 文件")

    all_dirs = []
    for project in PROJECT_LIST:
        p_name = project['name']
        if not os.path.exists(p_name): continue
        for case in os.listdir(p_name):
            case_path = os.path.join(p_name, case)
            if os.path.isdir(case_path):
                for angle in os.listdir(case_path):
                    angle_path = os.path.join(case_path, angle)
                    if os.path.isdir(angle_path) and "angle_" in angle:
                        all_dirs.append(angle_path)

    for target_dir in tqdm(all_dirs, desc="ref.gro 生成进度"):
        pdb_path = os.path.join(target_dir, "system_combined.pdb")
        info_path = os.path.join(target_dir, "assembly_info.txt")

        if not (os.path.exists(pdb_path) and os.path.exists(info_path)):
            continue

        # 1. 读取中心坐标 (单位: A)
        center_coords = None
        with open(info_path, 'r', encoding='utf-8') as f:
            for line in f:
                if "Center:" in line:
                    parts = line.split('[')[1].split(']')[0].split()
                    center_coords = np.array([float(x) for x in parts])
                    break

        if center_coords is None: continue

        # 2. 读取结构
        atoms = read(pdb_path)
        # 确保 ASE 读取了残基信息，如果没有则根据 hopg 原子数手动判定
        # (在此前的建模步骤中已确保前 len(hopg) 个原子属于 substrate)
        resnames = atoms.get_array('residuenames')
        atom_names = atoms.get_chemical_symbols()

        # 3. 构建 GRO 文件内容 (手动格式化)
        gro_lines = []
        gro_lines.append("ref")  # 第一行：标题
        gro_lines.append(f"{len(atoms)}")  # 第二行：原子总数

        # 转换坐标为 nm
        center_nm = center_coords / 10.0

        for i in range(len(atoms)):
            resname = resnames[i]
            atomname = atom_names[i]

            # 判断是否属于组装体
            if resname != 'hopg':
                pos_nm = center_nm
            else:
                pos_nm = atoms.positions[i] / 10.0

            # 标准 GRO 格式化字符串 (固定宽度)
            # %5d (残基编号) %-5s (残基名) %5s (原子名) %5d (原子编号) %8.3f %8.3f %8.3f (坐标)
            # 注意：原子编号和残基编号如果超过 99999 会截断，这是 GRO 标准
            res_num = (i // 100 + 1) % 100000  # 简单处理残基编号
            atom_num = (i + 1) % 100000

            line = f"{res_num:5d}{resname:<5s}{atomname:>5s}{atom_num:5d}{pos_nm[0]:8.3f}{pos_nm[1]:8.3f}{pos_nm[2]:8.3f}"
            gro_lines.append(line)

        # 最后一行：晶胞参数 (单位: nm)
        # GRO 要求输出 v1x v2y v3z (正交盒)
        cell_nm = atoms.get_cell().lengths() / 10.0
        gro_lines.append(f"{cell_nm[0]:10.5f}{cell_nm[1]:10.5f}{cell_nm[2]:10.5f}")

        # 4. 写入文件
        with open(os.path.join(target_dir, "ref.gro"), "w", encoding='utf-8') as f:
            f.write("\n".join(gro_lines) + "\n")

    print("\n✅ 阶段 D 完成。所有标准格式 ref.gro 已生成。")

def gen_top(PROJECT_LIST, GLOBAL_SETTINGS):
    run_sobtop_on_all_directories(PROJECT_LIST, GLOBAL_SETTINGS)
    generate_system_tops(PROJECT_LIST)
    generate_ref_gro(PROJECT_LIST)
# ====================================================
# ====================================================
# --- 顶层执行逻辑---
def main(PROJECT_LIST, GLOBAL_SETTINGS):
    # 阶段 A: 建模
    build_structures(PROJECT_LIST, GLOBAL_SETTINGS)
    # 阶段 B: hopg.itp和总的top的生成
    gen_top(PROJECT_LIST, GLOBAL_SETTINGS)

    print("\n✨ 全部工作流运行结束。")


if __name__ == "__main__":
    # --- 用户配置区 ---

    GLOBAL_SETTINGS = {
        'hopg_pdb': 'hopg/hopg_1layer.pdb',  # 确保为单层石墨 PDB
        'length_min': 120.0,
        'length_limit': 170.0,  # 超胞边长上限 (埃)
        'buffer': 5.0,  # 组装体边缘到石墨边缘的预留距离 (埃)
        'scan_angles': [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170],  # 扫描旋转角度
        'dense_range_params': (1.1, 1.1, 1),  # 数密度扫描范围 (start_t, end_t, points)
        # --- Sobtop 路径配置 ---
        'sobtop_bin': 'E:\md_base\sobtop',  # 请填写实际路径
    }

    PROJECT_LIST = [
        {
            'name': 'BDA_circle',
            'unit_pdb': 'assemble_units/BDA_circle_unit.pdb',
            'mol_config': [(36, 6), (19, 12)]        #[MOL1(atoms_per_mol, mol_count_in_unit), MOL2(atoms_per_mol, mol_count_in_unit)]
        },
        {
            'name': 'BDA_curve',
            'unit_pdb': 'assemble_units/BDA_curve_unit.pdb',
            'mol_config': [(36, 12), (19, 24)]
        },
        {
            'name': 'BDA_star',
            'unit_pdb': 'assemble_units/BDA_star_unit.pdb',
            'mol_config': [(36, 42), (19, 84)]
        },

    ]
    # main(PROJECT_LIST, GLOBAL_SETTINGS)
    # main中包含的子程序：
    # 构造组装体超胞和相应的hopg
    # build_structures(PROJECT_LIST, GLOBAL_SETTINGS)
    # 生成hopg.itp
    # run_sobtop_on_all_directories(PROJECT_LIST, GLOBAL_SETTINGS)
    # 组装为top
    # generate_system_tops(PROJECT_LIST)
    # 生成ref.gro
    # generate_ref_gro(PROJECT_LIST)

    # 阶段 C: 数密度扫描 做em和为eq准备输入文件
    # run_density_scan(PROJECT_LIST, GLOBAL_SETTINGS, dense_range_params=GLOBAL_SETTINGS['dense_range_params'])
    # 正式进行eq 的mdrun 并且进行prod的mdrun 并且在prod的xtc上进行带有energy group 的rerun
    run_production_and_rerun(PROJECT_LIST)
    # 生成.svg并且统计数据
    # summarize_results(PROJECT_LIST)
