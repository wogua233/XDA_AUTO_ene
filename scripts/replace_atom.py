# 替换.gjf文件中的原子
import os
def replace_atom(input_file, output_file, target_atom, replacement_atom):
    """
    读取 Gaussian 输入文件 (.gjf)，将指定的原子替换为另一种原子。
    """

    # 变量说明：
    # input_file: 字符串，待处理的原始 .gjf 文件路径。
    # output_file: 字符串，处理后保存的新文件路径。
    # target_atom: 字符串，需要被替换的目标原子符号（如 'Mg'）。
    # replacement_atom: 字符串，替换后的新原子符号（如 'Ca'）。
    # lines: 列表，存储从输入文件中读取的所有行。
    # new_lines: 列表，存储修改后的行数据。
    # columns: 列表，将当前行按空格分割后得到的列数据。

    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []
    target_atom_lower = target_atom.lower()

    for line in lines:
        stripped_line = line.strip()

        # 跳过空行或非坐标行（如以 % 或 # 开头的行）
        if not stripped_line or stripped_line.startswith('%') or stripped_line.startswith('#'):
            new_lines.append(line)
            continue

        columns = stripped_line.split()

        # 识别坐标行：通常第一列是元素符号，后面跟着 3 个坐标数值
        # 检查第一列是否匹配目标原子
        if columns and columns[0].lower() == target_atom_lower:
            # 替换第一列的元素符号
            # 变量说明：
            # original_leading_spaces: 字符串，提取原始行首的空格以保持格式对齐。
            # remaining_content: 字符串，除原子符号外的行剩余部分。

            original_leading_spaces = line[:line.find(columns[0])]
            # 重新构建该行，保留原有的坐标数据
            # split(maxsplit=1) 确保只切分出第一列，保留后续所有空格和坐标
            parts = stripped_line.split(maxsplit=1)
            if len(parts) > 1:
                new_line = f"{original_leading_spaces}{replacement_atom}    {parts[1]}\n"
            else:
                new_line = f"{original_leading_spaces}{replacement_atom}\n"
            new_lines.append(new_line)
        else:
            new_lines.append(line)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)


# 使用示例
if __name__ == "__main__":
    # 配置参数
    input_gjf = "C:\\Users\wogua\Desktop\XDA_AUTO_ene\\assemble_units\BDA_star_unit.gjf"
    output_gjf = "C:\\Users\wogua\Desktop\XDA_AUTO_ene\\assemble_units\IDA_star_unit.gjf"
    old_element = "Br"  # 想要替换掉的原子
    new_element = "I"  # 想要换成的原子
    print(input_gjf)
    if os.path.exists(input_gjf):
        replace_atom(input_gjf, output_gjf, old_element, new_element)
        print(f"替换完成：所有 {old_element} 已替换为 {new_element}。")
        print(f"结果已保存至: {output_gjf}")
    else:
        print(f"错误：未找到文件 {input_gjf}")