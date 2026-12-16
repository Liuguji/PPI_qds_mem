"""学习副本：从 code/core/diag_routines/spinless_fermion copy.py 提取，原函数体保留。
作者与许可见 SOURCE_NOTICE.txt；输入来源见 SOURCE_MANIFEST.json。"""

# 中文学习导航：这里是流方程共用的代数积木；pipeline.py 将它们组合成 ODE 右端项。
# “二次/四次”指费米算符展开的阶数：系数张量形状分别为 (n,n) 与 (n,n,n,n)。
# 先读两个掩码和 _extract_diag_torch，再读 con22/con42/con24，最后看生成元 η 的组装。
# 掩码按 n^4 展平以复用逐元素乘法；实际缩并仍以四维张量的指标语义书写。

try:
    import torch
except Exception:
    torch = None


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11072-11080
# 函数作用：生成 Torch 四次对角项掩码，对应 JAX ex_helper。
def _ex_helper_torch(n, device):
    """Mask for Hint diagonal elements: positions [i,i,j,j] and [i,j,j,i] set to 1."""
    # 四次项的“对角”按占据数结构定义，并非仅保留 i=j=k=l 的主对角线。
    # 连续四维张量 (a,b,c,d) 的展平下标为 a*n^3+b*n^2+c*n+d。
    mask = torch.zeros(n**4, dtype=torch.float32, device=device)
    view = mask.view(n, n, n, n)
    # Each diagonal moves the repeated axis to the end. Set the two n² planes
    # directly, including their harmless all-equal intersection.
    view.diagonal(dim1=0, dim2=1).diagonal(dim1=0, dim2=1).fill_(1.0)  # i,i,j,j
    view.diagonal(dim1=0, dim2=3).diagonal(dim1=0, dim2=1).fill_(1.0)  # i,j,j,i
    if mask.is_cuda and not mask.is_inference():
        mask._qds_ex = (n, mask._version)
    return mask


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11083-11090
# 函数作用：生成四次缩并结果掩码，清除 a==c 或 b==d 的位置。
def _no_helper_torch(n, device):
    """Mask for con42 result: zeros where a==c or b==d (torch equivalent of JAX no_helper)."""
    # 系数的两个产生指标是 a,c，两个湮灭指标是 b,d；同类指标重合的项被掩掉。
    # 这里仅清除重复指标，不会替代完整的张量反对称化，也不是数值大小阈值。
    mask = torch.ones(n**4, dtype=torch.float32, device=device)
    view = mask.view(n, n, n, n)
    view.diagonal(dim1=0, dim2=2).zero_()
    view.diagonal(dim1=1, dim2=3).zero_()
    if mask.is_cuda and not mask.is_inference():
        mask._qds_no = (n, mask._version)
    return mask


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11093-11100
# 函数作用：用 Torch 掩码分离 H2/H4 的对角与非对角部分。
def _extract_diag_torch(H2, Hint, ex_mask):
    """Torch equivalent of extract_diag: split H2/Hint into diagonal and off-diagonal parts."""
    # 第一次 diag 抽出对角向量，第二次 diag 重建仅含对角项的矩阵；V0 留下二次跃迁项。
    H2_0 = torch.diag(torch.diag(H2))
    V0 = H2 - H2_0
    # H4 的“对角”由 ex_mask 定义。两组均满足原张量 = 对角部分 + 剩余部分。
    Hint0 = (ex_mask * Hint.reshape(-1)).reshape(Hint.shape)
    Vint = Hint - Hint0
    return H2_0, V0, Hint0, Vint


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11103-11106
# 函数作用：计算两个二次矩阵的对易子 AB−BA。
def _con22_torch(A, B):
    """Matrix commutator [A, B] = AB - BA."""
    # 二次算符的对易子仍为二次算符，所以在系数层面直接做普通矩阵对易子即可。
    # 参数交换会改变符号，后续 η 与流方程的构造依赖这一顺序。
    return A @ B - B @ A


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11109-11118
# 函数作用：计算四次张量与二次矩阵的缩并对易子，并应用指标掩码。
def _con42_torch(A, B, no_mask):
    """Rank-4 tensor with rank-2 matrix contraction, antisymmetry-masked."""
    n = B.shape[0]
    # einsum 的重复指标负责求和，箭头右侧给出输出轴顺序；每项最后都得到 n^4 个系数。
    # B 分别作用到 A 的 d、c、b、a 四个槽位，符号依次 +、-、+、-；不能任意交换轴。
    con  = torch.einsum('abcd,df->abcf', A, B)
    con -= torch.einsum('abcd,ec->abed', A, B)
    con += torch.einsum('abcd,bf->afcd', A, B)
    con -= torch.einsum('abcd,ea->ebcd', A, B)
    # 四个缩并先相加，最后按统一输出指标清除重复产生/湮灭指标；掩码需与 n、设备匹配。
    con = (no_mask * con.reshape(n**4)).reshape(n, n, n, n)
    return con


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11121-11124
# 函数作用：计算二次矩阵与四次张量的对易子，复用 con42 并改变符号。
def _con24_torch(A, B, no_mask):
    """Rank-2 matrix with rank-4 tensor contraction."""
    # 利用 [A,B]=-[B,A] 复用同一个四次×二次实现，避免维护第二套指标和符号公式。
    return -_con42_torch(B, A, no_mask)


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:9008-9014
# 函数作用：用 Torch 二次、四次缩并从 H 的对角/非对角部分构造生成元 η。
def _build_eta_torch(H2_k, H4_k, ex_mask, no_mask):
    """从 H 构建生成元 η = [H0, V]（Torch 版本，所有 GPU 分支共用）"""
    # η 由“当前”H 的对角/非对角部分构成，ODE 在新状态求 RHS 时必须重新计算。
    H2_0, V0, Hint0, Vint = _extract_diag_torch(H2_k, H4_k, ex_mask)
    # η2=[H2_0,V0]；η4 取 [Hint0,V0]+[H2_0,Vint]。
    # 这里遵循所保留的截断公式，没有计算四次×四次对易子，不能视为完整多体对易子展开。
    eta2 = _con22_torch(H2_0, V0)
    eta4 = _con42_torch(Hint0, V0, no_mask) + _con24_torch(H2_0, Vint, no_mask)
    return eta2, eta4

