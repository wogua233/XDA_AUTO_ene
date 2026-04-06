# 根据模板检测分子，并且归属，原子按照分子类型排序，分子内原子按照模板中原子顺序排序，并且按要求加上额外电荷（He)

import numpy as np
import time
import os
from tqdm import tqdm
from ase import Atom, Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list, natural_cutoffs
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import networkx as nx
from networkx.algorithms import isomorphism
from collections import Counter

# ==================== 核心配置区 ====================
CONFIG = {
    'input_system': 'C:\\Users\wogua\Desktop\XDA_AUTO_ene\\assemble_units\BDA_curve_unit.gjf',
    'templates': {
        'Coronene': 'C:\\Users\wogua\Desktop\XDA_AUTO_ene\mol_temp\cor.pdb',
        'BDA': 'C:\\Users\wogua\Desktop\XDA_AUTO_ene\mol_temp\BDA_transH.pdb',
        'CDA': 'C:\\Users\wogua\Desktop\XDA_AUTO_ene\mol_temp\CDA_transH.pdb',
        'IDA': 'C:\\Users\wogua\Desktop\XDA_AUTO_ene\mol_temp\IDA_transH.pdb',
    },
    # 原子添加规则 (He 加在 C-Br 延长线上)
    # 格式: '模板名': [(元素, 碳索引A, 溴索引B, 延长距离)]
    # 注意: 索引为 PDB 序号减 1 (0-based)
    'atom_additions': {
        'BDA': [
            ('He', 3, 13, 2.22),  # 假设 PDB 中 C 为 4, Br 为 14
        ],
        'CDA': [
            ('He', 3, 17, 1.95),
        ],
        'IDA': [
            ('He', 3, 17, 2.35),
        ]
    },
    'output_file': 'BDA_curve_unit.pdb',
    'bond_mult': 1.1,  # 模板识别时的冗余系数
    'substrate_limit': 1000,  # 超过此原子数视为衬底
    'debug_mode': True,  # 是否导出未匹配的小分子
    'debug_dir': 'debug_output',
    # 手动补充白名单 (如果衬底 C-C 键在模板中未定义，请在此添加)
    'extra_bonds': {}
}


# ====================================================

def get_allowed_bonds(template_registry, mult=1.1):
    """
    分析所有模板，提取合法的成键类型及其最大允许距离
    """
    allowed_bonds = {}
    for name, t_data in template_registry.items():
        temp = t_data['atoms'].copy()
        temp.set_pbc(False)
        temp.center(vacuum=5.0)

        # 提取模板内所有物理键及其长度
        cutoffs = natural_cutoffs(temp, mult=mult)
        i, j, d = neighbor_list('ijd', temp, cutoffs)

        for idx in range(len(i)):
            pair = frozenset([temp.symbols[i[idx]], temp.symbols[j[idx]]])
            dist = d[idx]
            if pair not in allowed_bonds or dist > allowed_bonds[pair]:
                allowed_bonds[pair] = dist

    # 合并手动补充的键
    for pair, dist in CONFIG['extra_bonds'].items():
        if pair not in allowed_bonds:
            allowed_bonds[pair] = dist

    # 增加 10% 冗余度并打印
    print("\n[成键白名单(受限分割依据)]:")
    for pair, dist in allowed_bonds.items():
        allowed_bonds[pair] *= mult
        print(f"   - 允许配对: {set(pair)} | 最大截断距离: {allowed_bonds[pair]:.3f} Å")
    return allowed_bonds


def get_filtered_adjacency(system, allowed_bonds):
    """
    根据白名单过滤全体系的连通性，防止 Br-Br 等误连
    """
    max_search = max(allowed_bonds.values()) if allowed_bonds else 2.5
    i_raw, j_raw, d_raw = neighbor_list('ijd', system, cutoff=max_search)

    fi, fj = [], []
    for idx in range(len(i_raw)):
        u, v = i_raw[idx], j_raw[idx]
        dist = d_raw[idx]
        pair = frozenset([system.symbols[u], system.symbols[v]])

        if pair in allowed_bonds and dist <= allowed_bonds[pair]:
            fi.append(u)
            fj.append(v)
    return fi, fj


def get_molecule_graph(atoms, mult=1.1, is_template=False):
    if is_template:
        atoms = atoms.copy()
        atoms.set_pbc(False)
        atoms.center(vacuum=10.0)
    cutoffs = natural_cutoffs(atoms, mult=mult)
    i, j = neighbor_list('ij', atoms, cutoffs, self_interaction=False)
    G = nx.Graph()
    G.add_nodes_from([(n, {'element': atoms.symbols[n]}) for n in range(len(atoms))])
    G.add_edges_from(zip(i, j))
    return G


def process_additions(mol, template_name):
    if template_name not in CONFIG['atom_additions']:
        return mol
    for element, idx_a, idx_b, dist in CONFIG['atom_additions'][template_name]:
        vec = mol.positions[idx_b] - mol.positions[idx_a]
        unit_vec = vec / np.linalg.norm(vec)
        new_pos = mol.positions[idx_b] + unit_vec * dist
        mol.append(Atom(element, position=new_pos))
    return mol


def align_to_template(frag_atoms, t_data, m_id):
    frag_graph = get_molecule_graph(frag_atoms, mult=CONFIG['bond_mult'])
    nm = isomorphism.categorical_node_match('element', None)
    gm = isomorphism.GraphMatcher(t_data['graph'], frag_graph, node_match=nm)

    if not gm.is_isomorphic():
        if CONFIG['debug_mode']:
            write(f"{CONFIG['debug_dir']}/topo_err_{m_id}_{frag_atoms.get_chemical_formula()}.pdb", frag_atoms)
        return None

    new_order = [gm.mapping[i] for i in range(len(t_data['atoms']))]
    return frag_atoms[new_order]


# --- 主执行流程 ---
start_t = time.time()
if CONFIG['debug_mode'] and not os.path.exists(CONFIG['debug_dir']): os.makedirs(CONFIG['debug_dir'])

# 1. 预处理模板并建立白名单
print(f"🚀 启动任务。分析模板...")
template_registry = {}
for name, path in CONFIG['templates'].items():
    atoms = read(path)
    template_registry[name] = {
        'atoms': atoms,
        'graph': get_molecule_graph(atoms, mult=CONFIG['bond_mult'], is_template=True),
        'counter': Counter(atoms.symbols),
        'results': []
    }
allowed_bonds = get_allowed_bonds(template_registry, mult=CONFIG['bond_mult'])

# 2. 受限分割

print(f"\n[2/4] 正在执行受限成键分割 (全体系原子数: {len(read(CONFIG['input_system']))})...")
system = read(CONFIG['input_system'])
system.set_pbc(False)
fi, fj = get_filtered_adjacency(system, allowed_bonds)
adj_matrix = csr_matrix((np.ones(len(fi)), (fi, fj)), shape=(len(system), len(system)))
n_components, labels = connected_components(adj_matrix)
print(f"   - 识别到独立碎片: {n_components}")

# 3. 匹配与重构
print(f"\n[3/4] 正在执行图同构匹配与原子添加...")
unmatched_list = []
for m_id in tqdm(range(n_components), desc="碎片处理进度", unit="mol"):
    idx = np.where(labels == m_id)[0]
    frag = system[idx]
    f_count = Counter(frag.symbols)
    matched = False

    for name, t_data in template_registry.items():
        if f_count == t_data['counter']:
            aligned = align_to_template(frag, t_data, m_id)
            if aligned is not None:
                processed = process_additions(aligned, name)
                t_data['results'].append(processed)
                matched = True
                break

    if not matched and len(frag) < CONFIG['substrate_limit']:
        formula = frag.get_chemical_formula()
        unmatched_list.append(formula)
        if CONFIG['debug_mode']:
            write(f"{CONFIG['debug_dir']}/unmatched_{m_id}_{formula}.pdb", frag)

# 4. 汇总导出
print(f"\n[4/4] 正在生成最终体系...")
final_system = None
summary = []
for name, t_data in template_registry.items():
    summary.append(f"{name}: {len(t_data['results'])}")
    for mol in t_data['results']:
        if final_system is None:
            final_system = mol
        else:
            final_system += mol

if final_system:
    write(CONFIG['output_file'], final_system)
    print(f"✅ 处理完成 -> {CONFIG['output_file']}")
    print(f"📊 统计结果: {' | '.join(summary)}")
    if unmatched_list: print(f"⚠️ 未匹配小碎片数: {len(unmatched_list)} (Counter: {Counter(unmatched_list)})")
else:
    print("❌ 错误: 未识别到任何符合模板的分子。")

print(f"\n✨ 总耗时: {time.time() - start_t:.2f} 秒")