import re


def generate_vmd_commands(file_path):
    # 初始化数据变量
    data = {}

    # 匹配模式：寻找键名和随后的浮点数
    patterns = {
        'cx': r'Assembly_Center_X:\s*([\d.-]+)',
        'cy': r'Assembly_Center_Y:\s*([\d.-]+)',
        'cz': r'Assembly_Center_Z:\s*([\d.-]+)',
        'wx': r'BoundingBox_A \(X_width\):\s*([\d.-]+)',
        'wy': r'BoundingBox_B \(Y_width\):\s*([\d.-]+)'
    }

    try:
        with open(file_path, 'r') as f:
            content = f.read()
            for key, pattern in patterns.items():
                match = re.search(pattern, content)
                if match:
                    data[key] = float(match.group(1))
                else:
                    print(f"Error: 无法在文件中找到 {key} 相关的信息。")
                    return

        # 计算矩形边界
        # x_min = c_x - w_x / 2, x_max = c_x + w_x / 2
        # y_min = c_y - w_y / 2, y_max = c_y + w_y / 2
        x_min = data['cx'] - data['wx'] / 2
        x_max = data['cx'] + data['wx'] / 2
        y_min = data['cy'] - data['wy'] / 2
        y_max = data['cy'] + data['wy'] / 2
        z = data['cz']

        # 定义四个顶点坐标
        p1 = [x_min, y_min, z]
        p2 = [x_max, y_min, z]
        p3 = [x_max, y_max, z]
        p4 = [x_min, y_max, z]

        # 生成 VMD Tcl 命令
        vmd_script = [
            "# VMD 绘图脚本 - 自动生成",
            "draw delete all",
            "draw color yellow",
            "draw materials off",
            f"draw line {{{p1[0]:.3f} {p1[1]:.3f} {p1[2]:.3f}}} {{{p2[0]:.3f} {p2[1]:.3f} {p2[2]:.3f}}} width 2",
            f"draw line {{{p2[0]:.3f} {p2[1]:.3f} {p2[2]:.3f}}} {{{p3[0]:.3f} {p3[1]:.3f} {p3[2]:.3f}}} width 2",
            f"draw line {{{p3[0]:.3f} {p3[1]:.3f} {p3[2]:.3f}}} {{{p4[0]:.3f} {p4[1]:.3f} {p4[2]:.3f}}} width 2",
            f"draw line {{{p4[0]:.3f} {p4[1]:.3f} {p4[2]:.3f}}} {{{p1[0]:.3f} {p1[1]:.3f} {p1[2]:.3f}}} width 2"
        ]

        print("\n--- 请将以下命令复制到 VMD Tk Console ---")
        print("\n".join(vmd_script))
        print("------------------------------------------")

    except FileNotFoundError:
        print(f"错误：找不到文件 '{file_path}'")


# 调用函数，假设你的文件名是 data.txt
generate_vmd_commands('assembly_info.txt')