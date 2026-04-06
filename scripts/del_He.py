# 删除.gjf文件中的He原子
import os


def remove_mg_atoms(input_file, output_file):
    """
    读取 Gaussian 输入文件 (.gjf)，删除所有镁 (Mg) 原子坐标行。

    变量说明：
    input_file: 字符串，代表待处理的原始 .gjf 文件路径。
    output_file: 字符串，代表处理后保存的新文件路径。
    lines: 列表，存储从输入文件中读取的所有行字符串。
    stripped_line: 字符串，代表去除首尾空格后的当前行内容。
    columns: 列表，通过对行进行分词（split）得到的各列数据。
    """

    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:
        stripped_line = line.strip()

        # 跳过空行，直接保留到新列表中
        if not stripped_line:
            new_lines.append(line)
            continue

        # 将行按空格拆分
        columns = stripped_line.split()

        # Gaussian 坐标行通常以元素符号开头
        # 检查第一列是否为 He（忽略大小写）
        if columns and columns[0].lower() == 'he':
            continue

        new_lines.append(line)

    # 将结果写入新文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)


# 使用示例
if __name__ == "__main__":
    # 假设当前目录下有一个名为 'structure.gjf' 的文件
    input_gjf = "BDA_circle_unit.gjf"
    output_gjf = "BDA_circle_unit1.gjf"

    if os.path.exists(input_gjf):
        remove_mg_atoms(input_gjf, output_gjf)
        print(f"处理完成。已删除 He 原子，结果保存在: {output_gjf}")
    else:
        print(f"未找到文件: {input_gjf}")