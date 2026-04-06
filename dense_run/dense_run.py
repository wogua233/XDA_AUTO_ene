import numpy as np
import os
import shutil
import subprocess

from tqdm import tqdm

# --- MDP 模板内容 ---
EM_MDP_CONTENT = """
define =
integrator = cg
nsteps = 10000
emtol  = 100.0
emstep = 0.01
nstxout   = 100
nstlog    = 50
nstenergy = 50
periodic-molecules = no
pbc = xyz
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
DispCorr = no
freezegrps = hopg
freezedim = Y Y Y
constraints = none
"""

EQ_MDP_TEMPLATE = """
define =
integrator = md
dt         = 0.002
nsteps     = 100000
comm-grps  = system
energygrps = 
nstxout = 0
nstvout = 0
nstfout = 0
nstlog  = 500
nstenergy = 500
nstxout-compressed = 1000
compressed-x-grps  = system
tc-grps = system
annealing = single
annealing_npoints = 2
annealing_time = 0 100;ps
annealing_temp = 0 298.15
periodic-molecules = no
pbc = xyz
cutoff-scheme = Verlet
coulombtype   = PME
rcoulomb      = 1.0
vdwtype       = cut-off
rvdw          = 1.0
DispCorr      = no
Tcoupl  = V-rescale
tau_t   = 0.2 
ref_t   = 298.15 
gen_vel  = yes
gen_temp = 298.15
gen_seed = -1
freezegrps  = hopg
freezedim   = Y Y Y
constraints = hbonds
"""

# --- Production MDP 模板 ---
PROD_MDP_TEMPLATE = """
define =
integrator = md
dt         = 0.002
nsteps     = 50000
comm-grps  = system
energygrps = 
;
nstxout = 0
nstvout = 0
nstfout = 0
nstlog  = 500
nstenergy = 500
nstxout-compressed = 1000
compressed-x-grps  = system
;
tc-grps = system
;
periodic-molecules = no
pbc = xyz
cutoff-scheme = Verlet
coulombtype   = PME
rcoulomb      = 1.0
vdwtype       = cut-off
rvdw          = 1.0
DispCorr      = no
;
Tcoupl  = V-rescale
tau_t   = 0.2
ref_t   = 298.15
;
gen_vel  = no
gen_temp = 298.15
gen_seed = -1
;
freezegrps  = hopg
freezedim   = Y Y Y
constraints = hbonds
"""

def generate_restraint_block(num_atoms, g_val, r_val, k_val=1000):
    """生成 GROMACS 位置限制模块字符串"""
    lines = []
    for i in range(1, num_atoms + 1):
        lines.append(f"{i:5d}{2:5d}{g_val:5d}{r_val:8.3f}{k_val:8.0f}")
    return "\n".join(lines)


def run_density_scan(PROJECT_LIST, GLOBAL_SETTINGS, dense_range_params):
    """
    模块三：数密度扫描自动化
    dense_range_params: (start_t, end_t, points) 如 (0.9, 1.2, 5)
    """
    start_t, end_t, points = dense_range_params
    t_values = np.linspace(start_t, end_t, points)

    root_dir = os.getcwd()
    top_template_dir = os.path.join(root_dir, "top")

    all_angle_tasks = []
    for project in PROJECT_LIST:
        p_name = project['name']
        if not os.path.exists(p_name): continue
        for case in [d for d in os.listdir(p_name) if d.startswith("case_")]:
            case_path = os.path.join(p_name, case)
            for angle in [d for d in os.listdir(case_path) if d.startswith("angle_")]:
                all_angle_tasks.append((project, os.path.join(case_path, angle)))

    for project, angle_path in tqdm(all_angle_tasks, desc="数密度扫描总进度(主要是能量最小化)"):
        abs_angle_dir = os.path.abspath(angle_path)
        prefix = project['name'].split('_')[0]
        mol_config = project['mol_config']  # [(36, 20), (19, 15)] -> mol1(36原子), mol2(19原子)

        # --- 解析 assembly_info.txt 获取原始参数 ---
        rect_x, rect_y = 0.0, 0.0
        center_str = ""
        num_mol1 = 0
        info_file = os.path.join(abs_angle_dir, "assembly_info.txt")
        with open(info_file, 'r') as f:
            for line in f:
                if "Center:" in line:
                    center_str = line.split(':', 1)[1].strip()
                if "Rect:" in line:
                    parts = line.split(':')[1].split('x')
                    rect_x, rect_y = float(parts[0]), float(parts[1])
                if "num_mol1:" in line:
                    num_mol1 = int(line.split(':')[1].strip())

        for idx, t in enumerate(t_values, 1):
            dense_dir = os.path.join(abs_angle_dir, f"dense{idx}")
            em_dir = os.path.join(dense_dir, "em")
            eq_dir = os.path.join(dense_dir, "eq")
            os.makedirs(em_dir, exist_ok=True)
            os.makedirs(eq_dir, exist_ok=True)

            # --- 新增步骤：生成 density.txt ---
            # 计算缩放后的参数 (单位：埃)
            a_scaled = rect_x * np.sqrt(t)
            b_scaled = rect_y * np.sqrt(t)
            area_scaled = rect_x * rect_y * t
            mol_density = num_mol1 / area_scaled if area_scaled != 0 else 0

            with open(os.path.join(dense_dir, "density.txt"), "w") as f:
                f.write(f"Center: {center_str}\n")
                f.write(f"Rect_a: {a_scaled:.6f}\n")
                f.write(f"Rect_b: {b_scaled:.6f}\n")
                f.write(f"Area: {area_scaled:.6f}\n")
                f.write(f"COR_num: {num_mol1}\n")
                f.write(f"Molecular_Density: {mol_density:.6e}\n")

            # --- EM 阶段 ---
            with open(os.path.join(em_dir, "em.mdp"), "w") as f:
                f.write(EM_MDP_CONTENT)

            # 拷贝文件到 em
            shutil.copy(os.path.join(abs_angle_dir, "system_combined.pdb"), em_dir)
            shutil.copy(os.path.join(abs_angle_dir, "system.top"), em_dir)
            shutil.copy(os.path.join(abs_angle_dir, "hopg.itp"), em_dir)
            shutil.copy(os.path.join(top_template_dir, "cor.itp"), em_dir)
            shutil.copy(os.path.join(top_template_dir, f"{prefix}.itp"), em_dir)

            os.chdir(em_dir)
            with open("make_ndx.txt", "w") as f:
                f.write(f"r COR {prefix}\nq\n")
            subprocess.run("gmx24 make_ndx -f system_combined.pdb < make_ndx.txt", shell=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run("gmx24 grompp -f em.mdp -c system_combined.pdb -p system.top -o em.tpr -n index.ndx -maxwarn 1",
                           shell=True, stdout=open("grompp.log", "w"), stderr=subprocess.STDOUT)
            subprocess.run("gmx24 mdrun -v -deffnm em", shell=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            os.chdir(root_dir)

            # --- EQ 阶段 ---
            # 拷贝 em 结果和拓扑
            shutil.copy(os.path.join(em_dir, "em.gro"), eq_dir)
            shutil.copy(os.path.join(em_dir, "index.ndx"), eq_dir)
            shutil.copy(os.path.join(em_dir, "system.top"), eq_dir)
            for f_name in os.listdir(em_dir):
                if f_name.endswith(".itp"): shutil.copy(os.path.join(em_dir, f_name), eq_dir)
            shutil.copy(os.path.join(abs_angle_dir, "ref.gro"), eq_dir)

            # 计算 r 值 (埃 -> nm: *0.1)
            r_x = (rect_x * 0.1 * np.sqrt(t)) / 2.0
            r_y = (rect_y * 0.1 * np.sqrt(t)) / 2.0

            # 修改 system.top 并包含 Position Restraints
            with open(os.path.join(eq_dir, "system.top"), "r") as f:
                top_lines = f.readlines()

            new_top_lines = []
            for line in top_lines:
                new_top_lines.append(line)
                # 分子 1 (cor) 限制
                if '#include "cor.itp"' in line:
                    new_top_lines.append("[ position_restraints ]\n; atom  func  g  r  k\n")
                    new_top_lines.append(generate_restraint_block(mol_config[0][0], 3, r_x) + "\n")
                    new_top_lines.append(generate_restraint_block(mol_config[0][0], 4, r_y) + "\n")
                # 分子 2 (XDA) 限制
                elif f'#include "{prefix}.itp"' in line:
                    new_top_lines.append("[ position_restraints ]\n; atom  func  g  r  k\n")
                    new_top_lines.append(generate_restraint_block(mol_config[1][0], 3, r_x) + "\n")
                    new_top_lines.append(generate_restraint_block(mol_config[1][0], 4, r_y) + "\n")

            with open(os.path.join(eq_dir, "system_restrain.top"), "w") as f:
                f.writelines(new_top_lines)

            # 生成 eq.mdp
            with open(os.path.join(eq_dir, "eq.mdp"), "w") as f:
                f.write(EQ_MDP_TEMPLATE.replace("{PREFIX}", prefix))

            # 运行 EQ grompp
            os.chdir(eq_dir)
            subprocess.run("gmx24 grompp -f eq.mdp -c em.gro -p system_restrain.top -n index.ndx -r ref.gro -o eq.tpr",
                           shell=True, stdout=open("grompp_eq.log", "w"), stderr=subprocess.STDOUT)
            os.chdir(root_dir)

    print(f"\n✅ 数密度扫描任务(主要是能量最小化) (t={start_t}~{end_t}) 已全部部署并运行 EM/EQ。")


def run_production_and_rerun(PROJECT_LIST):
    """
    模块四：高通量 MD 运行与能量回放
    新增逻辑：如果 eq 目录下已存在 ener.edr，则跳过该目录。
    """
    print("\n" + "🚀" * 20)
    print("启动阶段 F: 平衡态运行、生产项采样及能量回放 (支持断点续跳)")

    root_dir = os.getcwd()

    # 1. 搜集所有有效的任务路径 (denseX/eq)
    tasks = []
    for project in PROJECT_LIST:
        p_name = project['name']
        prefix = p_name.split('_')[0]
        if not os.path.exists(p_name): continue

        for case in [d for d in os.listdir(p_name) if d.startswith("case_")]:
            case_path = os.path.join(p_name, case)
            for angle in [d for d in os.listdir(case_path) if d.startswith("angle_")]:
                angle_path = os.path.join(case_path, angle)
                for d_name in [d for d in os.listdir(angle_path) if d.startswith("dense")]:
                    eq_dir = os.path.join(angle_path, d_name, "eq")
                    if os.path.exists(eq_dir):
                        tasks.append((prefix, os.path.abspath(eq_dir)))

    # 2. 依次进入目录执行流程
    for prefix, abs_eq_dir in tqdm(tasks, desc="MD 生产项总进度"):
        os.chdir(abs_eq_dir)

        # --- 新增：检测最终产物 ener.edr，存在则跳过 ---
        if os.path.exists("ener.edr"):
            # print(f"\n[SKIP] -> {abs_eq_dir} 已检测到 ener.edr，跳过任务。")
            os.chdir(root_dir)
            continue

        try:
            # --- Step 1: 运行平衡态 MD ---
            print(f"\n[RUNNING EQ] -> {abs_eq_dir}")
            subprocess.run("gmx24 mdrun -v -deffnm eq", shell=True, check=True, stderr=subprocess.DEVNULL)

            # --- Step 2: 创建 prod.mdp ---
            with open("prod.mdp", "w", encoding='utf-8') as f:
                f.write(PROD_MDP_TEMPLATE)

            # --- Step 3: Production Grompp ---
            grompp_prod_cmd = (
                "gmx24 grompp -f prod.mdp -c eq.gro -t eq.cpt "
                "-p system_restrain.top -n index.ndx -r ref.gro -o prod.tpr -maxwarn 1"
            )
            subprocess.run(grompp_prod_cmd, shell=True, check=True, stdout=open("grompp_prod.log", "w"),
                           stderr=subprocess.STDOUT)

            # --- Step 4: 运行 Production MD ---
            print(f"[RUNNING PROD] -> {abs_eq_dir}")
            subprocess.run("gmx24 mdrun -v -deffnm prod", shell=True, check=True, stderr=subprocess.DEVNULL)

            # --- Step 5: 准备 Rerun ---
            shutil.copy("prod.mdp", "prod_enegroup.mdp")
            with open("prod_enegroup.mdp", "a", encoding='utf-8') as f:
                f.write(f"\n; ENERGY GROUPS\nenergygrps = hopg COR_{prefix}\n")

            # Rerun Grompp
            grompp_rerun_cmd = (
                "gmx24 grompp -f prod_enegroup.mdp -c eq.gro -t eq.cpt "
                "-p system_restrain.top -n index.ndx -r ref.gro -o prod_enegroup.tpr -maxwarn 1"
            )
            subprocess.run(grompp_rerun_cmd, shell=True, check=True, stdout=open("grompp_rerun.log", "w"),
                           stderr=subprocess.STDOUT)

            # --- Step 6: 执行 Rerun ---
            # Rerun 默认产生 ener.edr
            print(f"[RUNNING RERUN] -> {abs_eq_dir}")
            rerun_cmd = "gmx24 mdrun -rerun prod.xtc -s prod_enegroup.tpr"
            subprocess.run(rerun_cmd, shell=True, check=True, stderr=subprocess.DEVNULL)

            print(f"✅ 成功完成: {abs_eq_dir}")

        except subprocess.CalledProcessError:
            print(f"\n❌ 任务报错: {abs_eq_dir}，跳过此目录。")
        finally:
            os.chdir(root_dir)

    print("\n✨ 阶段 F: 所有任务链处理完毕（已跳过已完成目录）。")