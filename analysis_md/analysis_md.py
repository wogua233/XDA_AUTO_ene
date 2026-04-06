import csv
import os
import subprocess

import numpy as np
from tqdm import tqdm


def summarize_results(PROJECT_LIST):
    """
    阶段 G: 自动提取能量数据并汇总至根目录 data.csv
    """
    print("\n" + "📊" * 20)
    print("🚀 启动阶段 G: 数据统计与结果汇总")

    root_dir = os.getcwd()
    summary_rows = []

    # 1. 搜集所有包含 ener.edr 的 eq 目录
    tasks = []
    for project in PROJECT_LIST:
        p_name = project['name']
        if not os.path.exists(p_name): continue
        for case in [d for d in os.listdir(p_name) if d.startswith("case_")]:
            case_path = os.path.join(p_name, case)
            for angle in [d for d in os.listdir(case_path) if d.startswith("angle_")]:
                angle_path = os.path.join(case_path, angle)
                for dense in [d for d in os.listdir(angle_path) if d.startswith("dense")]:
                    eq_path = os.path.join(angle_path, dense, "eq")
                    # 只有存在 edr 文件才进行统计
                    if os.path.exists(os.path.join(eq_dir := os.path.abspath(eq_path), "ener.edr")):
                        tasks.append({
                            'project': p_name,
                            'mol_type': p_name.split('_')[0],
                            'super_cell': case.replace("case_", ""),
                            'angle': angle.replace("angle_", ""),
                            'angle_dir': os.path.abspath(angle_path),
                            'dense_dir': os.path.abspath(os.path.join(angle_path, dense)),
                            'eq_dir': eq_dir
                        })

    # 2. 遍历提取数据
    for task in tqdm(tasks, desc="提取能量数据"):
        eq_dir = task['eq_dir']
        os.chdir(eq_dir)

        # A. 生成 gmx_energy.txt 输入流
        with open("gmx_energy.txt", "w") as f:
            f.write("6\n8\n17\n0\n")

        # B. 运行 gmx energy 提取数据
        subprocess.run("gmx24 energy -f ener.edr -o energy.xvg < gmx_energy.txt",
                       shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # C. 计算时间平均能量
        c14_avg, csr_avg, ljsr_avg = 0.0, 0.0, 0.0
        if os.path.exists("energy.xvg"):
            data_lines = []
            with open("energy.xvg", "r") as f:
                for line in f:
                    if line.startswith(("@", "#")): continue
                    parts = line.split()
                    if len(parts) >= 4:
                        data_lines.append([float(parts[1]), float(parts[2]), float(parts[3])])

            if data_lines:
                data_array = np.array(data_lines)
                c14_avg, csr_avg, ljsr_avg = np.mean(data_array, axis=0)

        # D. 从 density.txt 读取面积
        area = "0.0"
        density_file = os.path.join(task['dense_dir'], "density.txt")
        if os.path.exists(density_file):
            with open(density_file, "r") as f:
                for line in f:
                    if "Area:" in line:
                        area = line.split(":")[1].strip()

        # E. 从 assembly_info.txt 读取 COR 数量
        cor_num = "0"
        info_file = os.path.join(task['angle_dir'], "assembly_info.txt")
        if os.path.exists(info_file):
            with open(info_file, "r") as f:
                for line in f:
                    if "num_mol1:" in line:
                        cor_num = line.split(":")[1].strip()

        # F. 存入结果行
        summary_rows.append([
            task['project'],
            task['mol_type'],
            task['super_cell'],
            cor_num,
            task['angle'],
            area,
            f"{c14_avg:.4f}",
            f"{csr_avg:.4f}",
            f"{ljsr_avg:.4f}"
        ])

        os.chdir(root_dir)

    # 3. 汇总写入根目录的 data.csv
    csv_header = ["project", "mol_type", "super_cell", "cor_num", "rotate_angle", "area_restrain", "Coulomb-14",
                  "Coulomb (SR)", "LJ-SR"]
    csv_path = os.path.join(root_dir, "data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(summary_rows)

    print(f"\n✅ 全部结果已汇总至: {csv_path}")