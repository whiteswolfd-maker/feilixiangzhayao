# 含铝炸药 PBXW-115 替换方案

## 原单半径 R50 方案逐项标注 + 完整方案

本文回答一个问题：把理想 TNT 换成含铝炸药 PBXW-115 后，原方案哪些部分被替换、哪些保留。原方案指
`docs/single_radius_r50_design.md` 记录的单半径 R50 ContactNet + AirNet 方案；含铝方案的代码在本仓库
`src/spherical_blast_pinn/contact_air/`。

标记约定：

```text
【保留】  与原方案相同，不改
【替换】  物理模型、材料或单位被替换
【新增】  原方案没有、含铝方案新增的环节
【待改】  设计已定，但代码尚未改到位
【已验证】 已跑通或有测试/数据支持
```

原则：

1. 理想炸药项目保持不动；本仓库独立。
2. 只替换炸药和产物侧；空气侧、网络结构、坐标映射、PDE、损失形式和训练流程尽量不动。
3. 论文只提供表 4.2 的材料/后燃参数；**不与论文表 4.4 做结果对比**（装药、网格、算法不同）。
4. 所有“有效参数”都写清楚是有效值，不冒充论文原值。

---

## 1. 替换总表

| # | 环节 | 原方案（理想 TNT） | 含铝方案（PBXW-115） | 标记 |
|---|---|---|---|---|
| 1 | 炸药 | TNT，ρ=1630 kg/m³，D=6930 m/s，p_CJ=21 GPa | PBXW-115，ρ=1792 kg/m³，D=5945.16 m/s，p_CJ=18.1157 GPa | 【替换】 |
| 2 | JWL 参数 | A=371.2 GPa，B=3.7471 GPa，R1=4.15，R2=0.95，ω=0.3；C 由 p_CJ 闭合 | A=372.9 GPa，B=5.412 GPa，R1=4.453，R2=1.102，ω=0.344；E0=6 GPa；不用 C | 【替换】 |
| 3 | 状态方程关键字 | `*EOS_JWL` | `*EOS_JWL_AFTERBURN`，OPT=3（Miller） | 【替换】 |
| 4 | 后燃 | 无 | Q0、QA、QM=0.68、QN=0.185；Q0/QA 用有效值 | 【新增】 |
| 5 | 单位制 | mm-tonne-s-MPa | g-cm-µs-Mbar | 【替换】 |
| 6 | 几何/网格 | R50/R100，R0=0.05/0.1 m，100 R0 外边界，50,000 单元，Δr=0.1/0.2 mm | 完全相同 | 【保留】 |
| 7 | 控制参数 | METH=2（van Leer），TSSFAC=0.2，EBC=1，中心起爆，球体积分数初始化 | 完全相同 | 【保留】 |
| 8 | 终止/输出 | 1 ms / 2 ms，d3plot 1 µs / 2 µs，约 1000 帧 | 完全相同 | 【保留】 |
| 9 | d3plot 导入 | 按 mm-tonne-s-MPa 换算到 SI | 按 g-cm-µs-Mbar 换算到 SI：cm→m，µs→s，g/cm³→kg/m³，Mbar→Pa | 【替换】 |
| 10 | 接触区间/激波/空气观测/事件对齐 | 原算法 | 算法不变，数值随新数据变 | 【保留】 |
| 11 | 前置解 CJ | TNT：V_cj=0.740909，u_cj=1795.5 m/s，c_cj=5073.6 m/s，p_CJ=21 GPa | PBXW：V_cj=0.713983，u_cj=1700.41 m/s，c_cj=4244.75 m/s，p_CJ=18.1157 GPa | 【替换】 |
| 12 | 产物释放 | JWL 等熵线 + 空气 Hugoniot 匹配 | Miller 后燃 ODE（非等熵，含 λQ）+ 空气 Hugoniot 匹配；`aluminized.py` | 【替换】/【已验证】 |
| 13 | 分离状态/归一化尺度 | TNT：R_sep=0.106506 m，u_sep=6960.79 m/s，p_sep=71.225 MPa 等 | PBXW 有效模型重算（候选值见 2.4） | 【替换】 |
| 14 | ContactNet 输出 | R_c(t)，53,833 参数，bounded_rs | 输出不变；产物压力闭合从 p_c(V) 改为 p_c(V,E,λ) | 【替换】/【待改】 |
| 15 | AirNet | 37,891 参数，ζ/τ/R0 输入 | 不变 | 【保留】 |
| 16 | 坐标映射/PDE | 球对称 Euler，ζ 移动坐标 | 不变 | 【保留】 |
| 17 | 损失函数 | PDE + 界面 + RH + 空气数据 + 接触区间 | 形式不变；界面损失里的 p_c 用新闭合 | 【保留】+【替换】 |
| 18 | 训练流程 | joint，6600 圈，λ 调度，contact weight 1 | 不变 | 【保留】 |
| 19 | R100 零样本 | 同一 R50 checkpoint，不重训 | 流程不变；用新的 R100 含铝数据 | 【保留】 |
| 20 | 验收/对比 | 能量/接触误差/空气 RMSE；TNT 经验公式 | 增加“正常结束 + 能量比 0.95–1.05”；不与表 4.4 对比 | 【新增】/【替换】 |

---

## 2. 完整方案（逐节）

### 2.1 数据生成（LS-DYNA）【替换 + 保留】

**保留的几何和控制：**

```text
一维球对称 ALE1D
R50：R0=0.05 m，外边界 5 m，50,000 单元，Δr=0.1 mm
R100：R0=0.10 m，外边界 10 m，50,000 单元，Δr=0.2 mm
METH=2，TSSFAC=0.2，EBC=1
中心起爆；球体积分数初始化
终止：R50 1 ms，R100 2 ms；d3plot 每 1 µs / 2 µs
```

R100 曾尝试把网格细化到 0.1 mm（100,000 单元），结果能量损失反而更大（1 ms 时 0.860），已放弃；
最终 R100 保持与理想基线一致的 0.2 mm。

**替换的材料和单位：**

TNT → PBXW-115（表 4.2）：

```text
ρ0  = 1.792 g/cm³
D   = 0.594516 cm/µs  = 5945.16 m/s
pCJ = 0.181157 Mbar   = 18.1157 GPa
A   = 3.729 Mbar      = 372.9 GPa
B   = 0.05412 Mbar    = 5.412 GPa
R1  = 4.453
R2  = 1.102
ω   = 0.344
E0  = 0.06 Mbar       = 6 GPa
```

后燃卡：

```text
OPT = 3（Miller）
QM  = 0.68
QN  = 0.185
Q0  = 有效值（见 2.2）
QA  = 有效值（见 2.2），p 用 Mbar
```

**单位制为什么换：** 在 mm-tonne-s-MPa 下，Miller 后燃的 Q0/QA 量级会让 ALE1D 在几十 µs 内
把压力顶爆；换成 g-cm-µs-Mbar 后，同样的物理参数才能正常推进。所有输出在导入时换回 SI。

**生产 deck：**

```text
R50：G:\50-500\nonideal\50\R50_pbxw115_prod\R50.k
R100：G:\50-500\nonideal\100\R100_pbxw115_prod\R100.k
失败保留：_R100_coarse_failed_0p2mm、_R100_fine_failed_q0p2
```

### 2.2 有效后燃参数【新增】

论文原值：Q0=6 GPa；a=0.028，p 用 GPa。换成 p 用 Mbar 时：

```text
a_Mbar = a_GPa * 100^n = 0.028 * 100^0.185 ≈ 0.0655
```

即论文对应的 Mbar 系数是 QA≈0.0655，不是 0.02。

当前 LS-DYNA 使用的**有效值**：

```text
Q0_eff = 1 GPa（最终；R100 2 ms 能量比 0.991717）
         1.5 GPa 在 1198 µs 报 out-of-range，不采用
QA_eff = 0.02（p 用 Mbar；约为论文速率的 0.3 倍）
QM     = 0.68
QN     = 0.185
```

规则：**取能让 R100 2 ms 正常结束且能量比 ≥0.95 的最大 Q0**。R50 必须用同一个 Q0/QA 重跑，
保证两个半径材料一致。

仿真的 deck 和 PINN 的产物闭合必须使用同一组 Q0_eff/QA_eff；`aluminized.py` 里默认的
`PBXW115`（Q=6 GPa、a=0.028、GPa 尺度）是论文名义模型，不能直接用于训练闭合。

### 2.3 数据导入【替换】

原导入脚本读取 d3plot 第一个体积平均 ALE 层，导出：

```text
r_left, r_right, radius
alpha_product, alpha_air
rho, u, p
valid_density, valid_velocity, valid_pressure
frame_times, frame_offsets
```

这些字段和算法都不变。替换的是单位换算：

```text
长度   cm      -> m      × 1e-2
时间   µs      -> s      × 1e-6
密度   g/cm³   -> kg/m³  × 1e3
压力   Mbar    -> Pa     × 1e11
速度   cm/µs   -> m/s    × 1e4
```

接触区间、激波识别、空气观测、事件对齐的规则与理想方案完全相同；只换数据。
R50 的 t0、R100 的 t0、帧数、空气观测数都按新数据重新计算。

导入结果：R50/R100 各 1002 states、50,000 cells；时间已换回秒（最后 1.000003 ms /
2.000036 ms）；最外层空气 1.225 kg/m³、101320 Pa；R50 1 ms 接触约 0.886 m，
R100 2 ms 约 1.797 m。

### 2.4 前置解【替换】

**CJ 状态**：PBXW-115（λ=0，Q0 不影响 CJ）：

```text
V_cj = 0.713983
p_cj = 18.1157 GPa
rho_cj = 2509.9 kg/m³
u_cj = 1700.41 m/s
c_cj = 4244.75 m/s
D_cj = 5945.16 m/s
```

**产物释放**：不再用 JWL 等熵线，改为 Miller 后燃 ODE：

```text
du/dV = c/V
dE/dV = -p
dλ/dV = rate * R0 / (3 u V^(2/3))
dt/dV = R0 / (3 u V^(2/3))
p = A(1-ω/(R1V))e^(-R1V) + B(1-ω/(R2V))e^(-R2V) + ω(E+λQ)/V
dλ/dt = a(1-λ)^m p^n
```

与空气强激波匹配：

```text
u = sqrt(2p / ((γ_a+1) ρ_a))
```

得到分离状态。`aluminized.py` 已实现并测试了 CJ、出流和 λ 的积分；这部分【已验证】。

**有效模型候选值**（`a=0.02`，p 用 Mbar，Hugoniot 匹配）：

| 模型 | R0 (m) | V_sep | R_sep (m) | p_sep (MPa) | u_sep (m/s) | E_total (GPa) | λ | 出流时间 (µs) |
|---|---|---|---|---|---|---|---|---|
| Q=1 GPa | 0.05 | 4.7988 | 0.08434 | 41.996 | 5345.0 | 0.2293 | 0.088 | 9.98 |
| Q=1 GPa | 0.10 | 4.9105 | 0.16997 | 42.323 | 5365.7 | 0.2811 | 0.172 | 20.19 |
| Q=1.5 GPa | 0.05 | 4.8579 | 0.08468 | 42.170 | 5356.0 | 0.2571 | 0.089 | 10.04 |
| Q=1.5 GPa | 0.10 | 5.0350 | 0.17140 | 42.672 | 5387.8 | 0.3353 | 0.174 | 20.45 |
| Q=2 GPa | 0.05 | 4.9192 | 0.08504 | 42.346 | 5367.2 | 0.2850 | 0.089 | 10.11 |
| Q=2 GPa | 0.10 | 5.1692 | 0.17290 | 43.033 | 5410.5 | 0.3901 | 0.175 | 20.72 |

Q=1.5 GPa 的候选值只作记录：R100 2 ms 验证中在 1198 µs 报 out-of-range，不采用；最终用 Q=1。

实际缓存（version 8，2026-11-25）：

```text
R50  t0=17.8907 us  Rc0=0.08644 m  Rs0=0.08687 m  t_end=999.896 us
R100 t0=36.0195 us  Rc0=0.17422 m  Rs0=0.17507 m  t_end=2000.059 us
观测点 2,057,556 / 2,051,577；1002 帧，993 帧有效激波
```

作为对照，论文名义 Q=6 GPa 模型（a=0.028，p 用 GPa）给出：
R0=0.05 m：R_sep=0.10325 m；R0=0.10 m：R_sep=0.23355 m。**这些名义值不用于和表 4.4 对比，
也不用于训练闭合**；训练闭合必须用上表的有效模型。

前置解的 `t_cj`、`t_sep`、`t0`、`Rc0`、`Rs0` 和 ε 按原公式重算：

```text
t_cj = 到 CJ 面的时间
t_sep = t_cj + ∫ dt/dV dV
ε = R_sep / [200 (D_s - u_sep)]
t0 = t_sep + ε
Rc0 = R_sep + u_sep ε
Rs0 = R_sep + D_s ε
```

这些数在最终 Q0 锁定后一次性算好，写入配置。

**归一化尺度**：形式不变，数值换成 PBXW 的分离状态：

```text
rho_scale = rho_a_sep
u_scale = u_a_sep
p_scale = p_a_sep
e_scale = e_a_sep
length_scale = R_sep
time_scale = R_sep / u_a_sep
```

### 2.5 ContactNet 的产物压力闭合【替换 / 待改】

原方案：

```text
V = V_sep (R_c/R_sep)^3
p_c = A e^(-R1 V) + B e^(-R2 V) + C / V^(1+ω)
```

这是**等熵、组分不变**的闭合，p_c 只是 V 的函数。

含铝方案：

```text
p_c = A(1-ω/(R1V))e^(-R1V) + B(1-ω/(R2V))e^(-R2V) + ω(E+λQ)/V
dλ/dt = a(1-λ)^m p_c^n
dE/dt = -p_c dV/dt
V = V_sep (R_c/R_sep)^3
```

关键变化：**p_c 不再只是 V 的函数，而是依赖后燃历史 (E, λ)**。界面条件

```text
p_air(R_c,t) = p_c(t)
```

仍然成立，但 p_c 要沿预测的 R_c(t) 积分 λ 和 E 才能得到。

代码现状（2026-11-25）：

```text
aluminized.py        PBXW115_EFFECTIVE + CJ/outflow ODE        【已验证】
precursor.py         product_model="miller" 分支，t0/Rc0/Rs0    【已验证】
models.py            MillerClosure + pressure_profile（沿 R_c 积分 λ/E）【已验证】
trainer.py           _miller_pressure 在 pde/contact 样本上插值 【已验证：20 圈 smoke】
data.py              cache version 8；p_c_at_t0 用 Miller 值    【已验证】
checkpoint version   5 -> 6
```

待改内容：

1. 用 `aluminized.MillerJWL`（有效 Q0/QA）替换 `JWLClosure`，或在训练前预计算
   p_c(V,λ,E) 表；
2. 界面损失、接触损失的 p_c 全部走新闭合；
3. checkpoint 版本和 cache 版本随字段变化升级；
4. 配置里增加炸药模型、单位制、Q0/QA 字段，不再默认 TNT。

### 2.6 AirNet / 坐标 / PDE【保留】

- AirNet：`[ζ, τ, R0]` → `rho,u,p`，10×64，softplus 正性；不变。
- 移动坐标：`L=R_s-R_c`，`ζ=(r-R_c)/L`，`v_g=R_c_dot+ζ L_dot`；不变。
- 球对称 Euler 三条残差和归一化；不变。
- 激波 RH 条件、`M>1` 硬失败；不变。
- 空气是理想气体，γ=1.4；不变。

### 2.7 损失与训练【保留 + 参数替换】

```text
L_total = L_flow + L_contact
L_flow  = λ_pde L_pde + λ_data L_air_data + L_interface + L_RH
L_contact = 1.0 * mean[(ReLU(low-R_c)/R0)^2 + (ReLU(R_c-up)/R0)^2]
λ_data: 0.9 -> 0.3，λ_pde: 0.1 -> 0.7，n_schedule=3300
joint，一次 backward，两个 Adam 同时 step
```

形式全部保留；只有 `L_interface` 里的 p_c 换成 2.5 的 Miller 闭合。归一化尺度换成 PBXW 的
分离状态。

### 2.8 R100 零样本【保留】

- 同一个 R50 checkpoint，不重训、不微调；
- 输入 R100 的激波轨迹 `R_s(t), D_s(t)` 和元数据；
- 不读取 R100 内部空气场和接触区间标签；
- 评价指标仍是 contact violation（cell）、coverage、rho/u/p RMSE。

原方案的已知问题保留：`R0` 以原始米制输入，R100 的 `R_s-R0` 更大，会把 `s` 的小偏差放大。
这不是换含铝炸药引入的，属于原方案的跨半径限制；如果要修，按原文档建议改成 `R0/R_sep`，
但那是独立改动，不在本次替换范围。

含铝模型还有一个额外的相似性例外：后燃使 R50/R100 的分离状态
（V_sep、p_sep、u_c_sep、D_s_sep）不再相同；跨半径共享检查只比较 V_cj，
分离状态按各自缓存使用。实测 R100 零样本 contact=11.1 cell（TNT 基线 18.67），
coverage 1.8%，air rho/u/p RMSE=0.211/0.0182/0.0043。

### 2.9 验收与对比【新增 / 替换】

**仿真验收：**

```text
正常结束（Normal termination）
能量比 total/initial 在 0.95–1.05
无 out-of-range forces / negative volume
```

**PINN 验收：**

```text
contact violation（cell）
air rho/u/p RMSE
与理想 TNT 基线在相同网格、相同半径下对比
```

**明确不做：**

```text
不与论文表 4.3/4.4 做数值对比
不拿论文的 d0=20/40 cm 结果当我们的验收目标
论文只用于表 4.2 的材料/后燃参数
```

经验公式（Henrych/KG）如保留，只作数量级参考，且必须写清 TNT 当量假设；不作为验收条件。

---

## 3. 当前状态（2026-11-25 00:30）

| 算例 | 网格 | Q0 | 结果 | 状态 |
|---|---|---|---|---|
| R50 1 ms | 0.1 mm | 2 GPa | 正常结束，999.989 µs，能量比 0.989728 | 数据有效；等最终 Q0 锁定后按同一 Q0 重跑 |
| R100 2 ms | 0.2 mm | 2 GPa | 1138 µs 报 out-of-range forces，能量比 0.9258 | 失败 |
| R100 2 ms | 0.1 mm | 2 GPa | 1006 µs 时能量比 0.8597，手动停止 | 失败；细化反而更差 |
| R100 2 ms | 0.2 mm | 1 GPa | 正常结束，2000.000 µs，能量比 0.991717 | 通过，作为保底 |
| R100 2 ms | 0.2 mm | 1.5 GPa | 1198 µs 报 out-of-range forces，能量比 0.9864 | 失败；不采用 |
| R50 1 ms | 0.1 mm | 1 GPa | 正常结束，999.984 µs，能量比 0.991982 | 通过；最终训练数据 |

数据导入已完成：

```text
G:\50-500\nonideal\50\r50_pbxw115_q0p1.npz
G:\50-500\nonideal\100\r100_pbxw115_q0p1.npz
各 3.2 GB，1002 states x 50,000 cells，SI
```

前置解/缓存/闭合已完成：

```text
R50/R100 cache version 8
t0 = 17.8907 / 36.0195 us
观测点 2,057,556 / 2,051,577
2 圈和 20 圈 smoke 通过（20 圈：air 15.7->12.7，contact 16.5->7.1）
```

6600 圈训练已完成（约 19 分钟）：

```text
训练 contact_data_cells_rmse = 1.70（最好 1.65）
R50 评估：contact 0.90 cell，coverage 23.7%，air rho/u/p = 0.210/0.0171/0.0069
R100 零样本：contact 11.1 cell，coverage 1.8%，air rho/u/p = 0.211/0.0182/0.0043
```

待办顺序：

1. Q0=1 GPa 已锁定；R50 0.991982、R100 0.991717，两个生产算例均正常结束；
2. 用同一 Q0 重跑 R50：已完成（R50_pbxw115_prod）；
3. ~~按 2.3 改导入单位~~：已完成，R50/R100 npz 已生成；
4. ~~按 2.4 重算前置解、t0、归一化~~：已完成；
5. ~~按 2.5 改 ContactNet 闭合、checkpoint/cache 版本~~：已完成；
6. ~~6600 圈训练~~：已完成；R50/R100 评估已出（见上）。

---

## 4. 限制（写论文时必须带）

1. **有效后燃参数**：Q0/QA 不是论文的 6 GPa/0.0655，而是为 ALE1D 能量守恒降下来的有效值；
   产物后期压力会偏低，不能声称复现了 PBXW-115 的全部后燃能量。
2. **网格**：R50 0.1 mm、R100 0.2 mm，与理想基线一致；R100 细化到 0.1 mm 的尝试失败，已放弃。
3. **产物区假设**：均匀状态；Miller 后燃只给压力/能量，不解析产物区粘性、热传导、混合和内部激波。
4. **非等熵**：含铝产物的膨胀不是等熵的；原 TNT 的 p(V) 闭合不适用于含铝，必须用 (E,λ) 闭合。
5. **不对比论文表 4.4**：配置不同，论文只提供材料参数。
6. **R100 零样本**：原方案的 R0 原始米制输入问题仍在；实测 11.1 cell（TNT 基线
   18.67 cell），主要瓶颈是 R0 输入，跨半径误差要单独报告。

---

## 5. 2026-11-25 R0 实验与代码审查更新

### 5.1 R0 输入实验

- 理想 TNT：去掉 R0 后，R100 接触 18.67 → 1.03 cell，R50/R100 峰值 RMS
  13.82/13.51% → 4.10%；R50 接触 0.69 → 1.03 cell、u 略差。理想数据自相似，
  R0 是冗余尺度标签，**理想模型去掉 R0**。
- 非理想 PBXW：去掉 R0 后，R50/R100 接触 0.90/11.1 → 1.27/27.6 cell，
  R100 p RMSE 0.0035 → 0.0079；峰值 R100 4.60 → 3.45% 略好，但接触和压力明显
  变差。afterburn 破坏相似性，**非理想保留 R0，A 仍是主模型**。
- 结论：R0 只保留为 `bounded_rs` 的物理下界；是否作为 MLP 特征取决于流动是否
  自相似，不能两个模型统一处理。

### 5.2 代码审查确认的问题

1. **air_data_loss 的 log 压力项**在原实现里把预测也 clamp 到环境压力，预测低于
   环境压力时梯度为 0。已改为预测侧 1 Pa 下限、目标侧保留环境压力下限；需要
   重跑 A 和无 R0，旧结果不能与新结果混用。
2. **数据标签是每步预算，不是固定标签池**：512 全时段 + 64 t0 是每步抽样，
   6600 步会访问远多于 576 个不同标签；不能声称“总共 576 个标签”。
3. **PDE 对比是映射域 (t,ζ) 残差**：不同 ContactNet 的 R_c(t) 不同，同一 ζ 不是
   同一物理 r；脚本已增加 `pde_scope`，只有 ContactNet 权重相同时才是同一物理点。
4. **峰值评估**：`compare_empirical.py` 不再在标准剖面缺失/窗口为空时退回单点
   `p_inner`，改用 `valid_pressure` 并拒绝预测时间范围外的查询；论文要区分
   “沿激波轨迹的峰值”和“固定测点压力时程峰值”。
5. **joint 模式是单向耦合**：ContactNet 只受接触标签监督，PDE/界面/RH 不反传；
   论文应写“数据驱动接触面 + 物理约束空气场”，不能宣称物理约束帮助接触面外推。
   R100 是“给定目标算例实测激波轨迹、无微调”的跨半径空气场预测。

---

## 6. 2026-11-25 接触面误差诊断与优化

### 6.1 结论先行

- **R50 的接触误差是优化预算不足，不是标签或容量。** 官方 evaluate 为
  0.90 cell 平均 violation / 1.70 cell RMSE；同一损失、同一架构的独立接触子问题
  拟合约 2.6 万步可到 0.06 / 0.13 cell；对同一标签做 degree-30 Chebyshev
  最小二乘可到 0.12–0.16 cell。6600 loop 的 joint 训练只给 ContactNet 6600 步
  Adam，损失下降 6 个数量级后 Adam 第二矩已陈旧，训练结束时仍在下降。
- **R100 零样本接触误差不能由 R50-only 训练识别。** 训练只见过 R0=0.05，
  raw R0 的第一层列与 bias 完全共线：把该列和 poly R0 系数置零并补偿 bias 后，
  R50 预测逐位不变，R100 预测从 13.25 变到 30.0 cell；gauge 扫描给出 8.9–122 cell。
  所以当前 11.1 cell 是**测试集上选出的 gauge**，不是泛化估计。尺度不变基线
  （no-R0）约 27.6 cell，`R0/R_sep` 约 36.8 cell。
- 数据本身确实非自相似：R100 的 `s=(Rc-R0)/(Rs-R0)` 在相同 theta 下比 R50 大
  约 +0.00325（最大 +0.00476），对应 `lambda_sep` 0.088→0.172、V_sep +2.3%、
  E_sep −23%。一个正确的常数 s 偏移会把 R100 降到约 3.5 cell，但该偏移在
  R50 数据里没有可识别信号。
- **唯一合同内的根治办法：增加至少一个非 R100 的训练半径**（例如 R75 或
  R150），让 R0 方向由数据识别。继续在 R50-only 上调架构/损失，只会改变
  gauge 而不会产生可泛化的尺度律。

### 6.2 已实现改动

- `training.contact_inner_steps`（本轮 4）与 `training.contact_learning_rate`
  （本轮 2e-4）：每个 loop 额外做 ContactNet-only Adam 更新，复用同一批标签、
  不消耗训练随机数、不更新 AirNet，并逐步做梯度隔离/参数未移动检查。
  新配置 `configs/contact_air/nonideal_pbxw115_contactinner.yaml`（`loops: 6600`）。
- 检查点 version 7；version 6 仍可用于 predict/evaluate；`describe_matches`
  只比较行为字段，修复旧检查点因新增纯描述键（`r0_geometry_role`）被误拒的问题。
- `evaluate` 增加 cell 单位 mean/RMSE、正宽/零宽 coverage、signed offset（仅诊断，
  不是训练标签）、时间网格分辨率；`predict --n-times` 默认 1024。
- joint 训练写入正确的 `stage_state`；续训核对 `training_mode`；joint 下拒绝
  `contact_target="point"`（该目标只在 alternating 实现）。

### 6.3 结果

`outputs/contact_air_pbxw115_contactinner/`，6600 loop，4 内步/loop（26,400
ContactNet 步），contact lr 2e-4，其余与 baseline 相同；R100 只在最后评估一次。

| 指标 | baseline（1 步/loop） | contactinner（4 步/loop） | 变化 |
|---|---:|---:|---:|
| R50 接触 mean（cell） | 0.883 | **0.187** | −79% |
| R50 接触 RMSE（cell） | 1.675 | **0.467** | −72% |
| R50 接触 coverage | 23.7% | **47.0%** | +23.3 pp |
| R50 空气 rho/u/p RMSE | 0.02333 / 0.00975 / 0.00782 | 0.02239 / **0.00616** / 0.00752 | −4% / **−37%** / −4% |
| R100 接触 mean（raw gauge） | 11.09 | 12.80 | +15%（gauge 摆动） |
| R100 接触 mean（gauge-zero） | 27.60 | 27.43 | ≈0 |
| R100 空气 rho/u/p RMSE | 0.02179 / 0.00981 / 0.00351 | 0.02073 / **0.00659** / 0.00338 | −5% / **−33%** / −4% |
| max abs(Rc_dot) | 22.5 km/s | **5.2 km/s** | −77% |

对比用两边各自 1024 时间点的预测网格（baseline 的旧 JSON 用 983 点，官方数为
0.899/1.698；1024 网格下为 0.883/1.675，差异是插值，不是模型变化）。

关键读法：

- R50 接触误差降了约 4.7 倍（mean）/ 3.6 倍（RMSE），且 signed offset 约 0，
  说明不是把误差移到区间另一侧。
- **R100 空气场（真正的零样本指标）改善明显**：u RMSE −33%，rho/p −4–5%。
  原因是更好的 ContactNet 同时给出更准的 `zeta` 映射和更平滑的 `Rc_dot`
  （端点尖峰 22.5→5.2 km/s），AirNet 的网格速度和数据坐标因此更物理。
- R100 接触 raw 指标从 11.09 变 12.80，但 gauge-zero 基线 27.60→27.43 基本不变：
  这是单半径目标下不可识别的 R0 gauge 在两次训练间的摆动，不是物理退化。
  不能用 raw R100 接触数比较两个模型。

复现命令（配置已固定 `loops: 6600`，不需要 `--max-loops`）：

```bash
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air train   --config configs/contact_air/nonideal_pbxw115_contactinner.yaml   --cases all --output-dir outputs/contact_air_pbxw115_contactinner
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air predict   --config configs/contact_air/nonideal_pbxw115_contactinner.yaml   --case r50_pbxw115_q0p1   --checkpoint outputs/contact_air_pbxw115_contactinner/last.pt   --output outputs/contact_air_pbxw115_contactinner/pred_r50.npz   --n-times 1024 --n-zeta 64
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air evaluate   --config configs/contact_air/nonideal_pbxw115_contactinner.yaml   --case r50_pbxw115_q0p1   --prediction outputs/contact_air_pbxw115_contactinner/pred_r50.npz   --output outputs/contact_air_pbxw115_contactinner/eval_r50.json
```

baseline 的同网格对比预测/评估在
`outputs/contact_air_pbxw115_contactinner/baseline_1024/`。

### 6.4 下一步（按优先级）

1. **生成 R75 或 R150**（同一 Q0=1 GPa / QA=0.02 deck），导入为标准一维源并
   build-cache，设 `role: train`；R100 保持 `role: test`。用 R75 或 R50
   holdout 选超参，绝不用 R100 选。
2. 用更平滑的时间基（`chebyshev_degree: 10` 或曲率惩罚）压掉 Chebyshev-30 的
   22 km/s 端点尖峰；它不影响接触位置标签，但污染 AirNet 的网格速度。
   在 R75 上验证，不要按 R100 选。
3. 修复 `CaseData.subset_frames` 改变 time-input window 的问题，再启用
   R50 holdout 验证。
4. 明确 similarity 时间输入：文档的 `T_star/similarity_input_divisor` 还是
   当前实现的 `(t-t0)/(t_end-t0)`。两者都不能解释 R100 偏移，但合同和可复现性
   必须统一。
5. Miller 产物闭合：当前从 `(E0, lambda=0)` 在 t0 重启，`p_c(t0)` 约为测量接触侧
   压力的 13 倍，AirNet 的 ζ=0 压力因此低 1.8–2.5 倍；改用 `(E_sep, lambda_sep)`
   会让 interface log-MSE 从 0.022 升到 2.18 并把 E 推成负值。均匀产物闭合无法
   表示晚期 pV/ω 增长。建议停止把未标定的 p_c 当作 AirNet 的硬压力目标，或
   重新标定/替换产物模型；这是独立的物理决策。
6. 多种子重复并报告全部种子；不要只挑对 R100 有利的 gauge。

### 6.5 Gauge-free 接触坐标实验（separation_ratio + shock_progress）

6.1 的 gauge 分析说明：只要 ContactNet 有一个自由的 raw-R0 输入列，单半径训练
就无法确定它的尺度斜率。为了完全移除这个自由度，增加了可选形式：

```text
R_c = R_sep * exp(raw)
raw = Chebyshev_30( 2 * log(R_s/R0)/log(30) - 1 )
```

- `R_sep`、`R0` 是每例已知量（前置/装药），`R_s(t)` 是预测时给定的实测激波轨迹；
- 输入只有无量纲的激波进度 `log(R_s/R0)`，**没有 raw R0 列**，所以不存在
  上一节的 gauge；
- `training.contact_warm_start: interval_lower` 在 loop 1 前用区间**下界**
  （标签，不是中点）对多项式 skip 做一次 ridge 最小二乘，并把 MLP 输出头置零；
  随后仍最小化普通区间 hinge，不消耗随机数；
- 配置：`configs/contact_air/nonideal_pbxw115_sepcoord.yaml`。

为什么是这个坐标：在相同 `log(R_s/R0)` 下，实测 `R_c/R_sep` 曲线在 R50/R100
之间比 `(R_c-R0)/(R_s-R0)` 更接近塌缩；对 R50 标签做 degree-25/30 最小二乘
（只用 R50）再原样应用到 R100，得到 **7.2 cell mean / 9.1 RMSE**，而
`(R_c-R0)/(R_s-R0)` 是约 28 cell。这直接说明两例不是“无规律”，而是存在一个
低维、平滑的非自相似趋势；但**坐标是在看过 R100 诊断后从 25 个候选里选的**，
两点数据无法区分“规律”和“巧合”。

结果（6600 loop，warm start + 普通 hinge；R100 只在最后评估一次）：

| 指标 | baseline（raw R0） | contactinner | sepcoord | **sepcoord_nor0（全 gauge-free）** |
|---|---:|---:|---:|---:|
| R50 接触 mean / RMSE（cell） | 0.883 / 1.675 | 0.187 / 0.467 | **0.016 / 0.050** | **0.016 / 0.050** |
| R50 接触 coverage | 23.7% | 47.0% | **82.9%** | **82.9%** |
| R100 接触 mean / RMSE（cell） | 11.09 / 13.24 | 12.80 / 15.05 | **7.20 / 9.13** | **7.20 / 9.13** |
| R100 接触 gauge-zero | 27.60 / 30.00 | 27.43 / 29.95 | **无 gauge（无 R0 列）** | **无 gauge** |
| R50 空气 rho/u/p RMSE | 0.02334/0.00975/0.00783 | 0.02240/0.00616/0.00752 | 0.02461/0.00845/0.00760 | **0.02063/0.00720/0.00720** |
| R100 空气 rho/u/p（raw） | 0.02180/0.00981/0.00351 | 0.02073/0.00659/0.00338 | 0.02522/0.01214/0.01966 | **0.02300/0.00643/0.00683** |
| R100 空气 p（gauge-zero） | 0.00780 | 0.00750 | 0.00718 | **无需 gauge（已去掉 R0）** |

读法：

- sepcoord 的 R50 接触 0.016/0.050 cell 已接近多项式拟合下限（0.013–0.05）；
  R100 接触 7.20/9.13 是**无 R0 自由列**的结果，不再是 gauge 摆动。
- **AirNet 也有同样的 raw-R0 gauge**：同一 R50 拟合下，把 AirNet 第一层 R0 列
  置零并补偿 bias（R50 逐位不变），R100 p RMSE 会从 0.0034 变 0.0075
  （contactinner）或从 0.0197 变 0.0072（sepcoord）。所以跨 run 比较 raw R100
  空气 p 是无效的；必须看 gauge-zero。sepcoord 的 raw p 变差是 AirNet 的 gauge
  抽取不利，不是接触坐标的物理退化。
- gauge-zero 空气 u：baseline 0.0090 → contactinner 0.0058 / sepcoord 0.0078，
  说明“更准的接触几何”确实改善了 u（约 35%），但 p 的 raw 改善主要是 gauge。
- **完全 gauge-free 组合**（sepcoord ContactNet + AirNet `include_r0: false`，
  `outputs/contact_air_pbxw115_sepcoord_nor0/`）：R50 接触 0.016/0.050、
  R100 接触 7.20/9.13；R100 空气 rho/u/p = 0.02300/0.00643/0.00683。
  这是目前最诚实、最可复现的跨半径数字：没有哪个网络依赖 raw R0 的随机斜率。
  与 baseline 的 raw p=0.00351 相比，p 略差，但那个 raw p 是 AirNet 的 gauge 抽取；
  与 gauge-zero 0.00780 相比，p 改善约 12%，u 改善约 29%（0.00901→0.00643）。

**必须带上的限制**：该坐标和 7 cell 量级的 R100 数字使用了 R100 诊断来选坐标，
不是独立的零样本证据。写论文前应生成 R75 或 R150 并在其上验证；如果没有新
半径，只能把它作为“诊断/实验”，并同时报告 gauge-zero 基线（约 27.5 cell）和
raw-R0 的 gauge 摆动范围。
