# DRAMP 3.0 数据完整性审计

生成时间：2026-10-25T16:49:22  
来源：DRAMP 3.0，下载日期 2026-10-25  
解析：标准库 xlsx/txt/fasta 解析器

## 1. 下载清单

| 文件 | 大小 (MB) | SHA256 (前16位) | 状态 |
|---|---:|---|---|
| `general_amps.xlsx` | 2.82 | `1f376e89596a01e0` | OK |
| `general_amps.txt` | 12.61 | `4e044b3a4d9fcfc2` | OK |
| `general_amps.fasta` | 0.46 | `8326ff308eb3ae67` | OK |
| `Anti-Gram-_amps.xlsx` | 0.79 | `8c1881abeae69e2c` | OK |
| `Anti-Gram-_amps.txt` | 3.08 | `b816de63b103da4b` | OK |
| `Anti-Gram-_amps.fasta` | 0.09 | `3c1b5d0fb323baf6` | OK |
| `Anti-Gram-positive_amps.xlsx` | 0.87 | `f5536faf27c4d3bb` | OK |
| `Anti-Gram-positive_amps.txt` | 3.32 | `7a04357043877da4` | OK |
| `Anti-Gram-positive_amps.fasta` | 0.10 | `348cada15ae82f59` | OK |
| `Antibacterial_amps.xlsx` | 1.77 | `2b6c794856184398` | OK |
| `Antibacterial_amps.txt` | 4.12 | `18cf52751d95cf4c` | OK |
| `Antibacterial_amps.fasta` | 1.02 | `a0d484eb6176e123` | OK |
| `specific_amps.xlsx` | 0.82 | `750d88879563be77` | OK |
| `specific_amps.txt` | 10.15 | `e8b78e8add88668a` | OK |
| `specific_amps.fasta` | 0.19 | `6a2f16041ac5f4a4` | OK |
| `natural_amps.xlsx` | 0.81 | `60b1593888faf11b` | OK |
| `natural_amps.txt` | 2.08 | `fbaebb527695785e` | OK |
| `natural_amps.fasta` | 0.52 | `2cda2c81438fffe0` | OK |
| `candidate_amps.xlsx` | 1.08 | `6efe41f612b258f7` | OK |
| `candidate_amps.txt` | 9.60 | `e97b47cc54ab750d` | OK |
| `candidate_amps.fasta` | 0.19 | `d86c7cd871d8cb54` | OK |
| `clinical_amps.xlsx` | 0.03 | `d2b2d14c8ca9d404` | OK |

共 22 个文件，清单见 `data/manifests/dramp_sources.csv`。

## 2. 逐文件概览

| 文件 | 记录数 | 有效标准AA序列 | 唯一序列 | 严格线性游离端 | +C端酰胺化 | 长度中位数 | 目标菌种覆盖 | MIC文本覆盖 | 溶血覆盖 | 毒性覆盖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `general_amps.xlsx` | 12784 | 10951 | 10211 | 2813 | 4096 | 20 | 12777 | 5020 | 5703 | 7579 |
| `Anti-Gram-_amps.xlsx` | 2562 | 2504 | 2406 | 249 | 716 | 19.5 | 2562 | 2193 | 1401 | 914 |
| `Anti-Gram-positive_amps.xlsx` | 2733 | 2663 | 2548 | 237 | 714 | 20 | 2733 | 2239 | 1339 | 922 |
| `Antibacterial_amps.xlsx` | 28702 | 27311 | 24046 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| `specific_amps.xlsx` | 6321 | 5909 | 5890 | 5710 | 5710 | 20 | 342 | 192 | 377 | 412 |
| `natural_amps.xlsx` | 13537 | 13100 | 12542 | 0 | 0 | 20.0 | 0 | 0 | 0 | 0 |
| `candidate_amps.xlsx` | 5909 | 5909 | 5890 | 5710 | 5710 | 20 | 0 | 0 | 0 | 0 |
| `clinical_amps.xlsx` | 96 | 40 | 37 | 0 | 0 | 18.5 | 94 | 84 | 0 | 0 |

> “严格线性游离端”= 标准 20 AA、长度 5–50、Linear、L 构型、N 端游离、C 端游离；“+C端酰胺化”= 在此基础上允许 C 端 Amidation。

## 3. 关键字段是否存在

| 文件 | DRAMP_ID | Sequence | Sequence_Length | Activity | Target_Organism | Hemolytic_activity | Cytotoxicity | Linear/Cyclic/Branched | N-terminal_Modification | C-terminal_Modification | Stereochemistry |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `general_amps.xlsx` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Anti-Gram-_amps.xlsx` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Anti-Gram-positive_amps.xlsx` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Antibacterial_amps.xlsx` | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `specific_amps.xlsx` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `natural_amps.xlsx` | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `candidate_amps.xlsx` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `clinical_amps.xlsx` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |

## 4. 一致性检查

| 数据集 | xlsx 序列 | txt 序列 | fasta 序列 | xlsx 独有(txt) | txt 独有 | xlsx=fasta |
|---|---:|---:|---:|---:|---:|---|
| `general_amps` | 11481 | 11481 | 11481 | 0 | 0 | True |
| `Anti-Gram-_amps` | 2456 | 2456 | 2456 | 0 | 0 | True |
| `Anti-Gram-positive_amps` | 2608 | 2608 | 2608 | 0 | 0 | True |
| `Antibacterial_amps` | 25312 | 25312 | 25312 | 0 | 0 | True |
| `specific_amps` | 6200 | 6200 | 6200 | 0 | 0 | True |
| `natural_amps` | 12916 | 12916 | 12916 | 0 | 0 | True |
| `candidate_amps` | 5890 | 5890 | 5890 | 0 | 0 | True |

- `Anti-Gram-_amps` 是否全部包含在 `general_amps` 中：**是**（Anti-Gram 2456 条，缺失 0 条）。

## 5. 序列质量与修饰分布

### `general_amps.xlsx`

- 空序列：0；非标准氨基酸序列：1833；完全重复（有效序列）：740
- `Sequence_Length` 与实际长度不一致：117
- 长度范围：2 / 20 / 122
- Linear/Cyclic/Branched：[{'value': 'Linear', 'count': 6878}, {'value': 'Not included yet', 'count': 4167}, {'value': 'Cyclic', 'count': 1559}, {'value': '', 'count': 143}, {'value': 'Not found', 'count': 8}, {'value': 'Branched', 'count': 6}, {'value': 'Tetrameric', 'count': 3}, {'value': 'Dimer', 'count': 3}]
- Stereochemistry 前几项：[{'value': 'L', 'count': 7880}, {'value': 'Not included yet', 'count': 4171}, {'value': 'Mix', 'count': 485}, {'value': 'D', 'count': 119}, {'value': 'Mixed(D-Leu9)', 'count': 15}, {'value': 'Not found', 'count': 7}, {'value': 'Mixed(D-Pro10)', 'count': 5}, {'value': 'L (to be determined)', 'count': 4}]
- N 端修饰前几项：[{'value': 'Free', 'count': 6785}, {'value': 'Not included yet', 'count': 4201}, {'value': 'Acetylation', 'count': 569}, {'value': 'No specific N-terminal', 'count': 139}, {'value': 'FITC', 'count': 109}, {'value': 'Cyclization (N termini to C termini)', 'count': 99}]
- C 端修饰前几项：[{'value': 'Free', 'count': 4902}, {'value': 'Not included yet', 'count': 4201}, {'value': 'Amidation', 'count': 2844}, {'value': 'No specific C-terminal', 'count': 139}, {'value': 'Cyclization (C termini to N termini)', 'count': 63}, {'value': 'Cyclization (Cys27 and Cys33)', 'count': 45}]

### `Anti-Gram-_amps.xlsx`

- 空序列：0；非标准氨基酸序列：58；完全重复（有效序列）：98
- `Sequence_Length` 与实际长度不一致：11
- 长度范围：2 / 19.5 / 101
- Linear/Cyclic/Branched：[{'value': 'Not included yet', 'count': 1296}, {'value': 'Linear', 'count': 841}, {'value': 'Cyclic', 'count': 421}, {'value': 'Branched', 'count': 2}, {'value': 'stapled peptide', 'count': 1}, {'value': '', 'count': 1}]
- Stereochemistry 前几项：[{'value': 'Not included yet', 'count': 1296}, {'value': 'L', 'count': 1200}, {'value': 'D', 'count': 19}, {'value': 'L (to be determined)', 'count': 3}, {'value': 'Mixed (D-Leu9)', 'count': 3}, {'value': 'Mixed(D-Arg4, D-Arg7, D-Arg10, D-Arg21, D-Arg24)', 'count': 3}, {'value': 'Mixed(D-Phe)', 'count': 2}, {'value': 'Mixed(D-Pro8)', 'count': 2}]
- N 端修饰前几项：[{'value': 'Not included yet', 'count': 1296}, {'value': 'Free', 'count': 1183}, {'value': 'No specific N-terminal', 'count': 31}, {'value': 'Guanidation (Orn1 conjugated with N,N,N′,N′-tetramethylguanidino)', 'count': 7}, {'value': 'Cyclization (N termini to C termini)', 'count': 5}, {'value': 'Acylation (Gly1 conjugated with a palmitoyl group)', 'count': 5}]
- C 端修饰前几项：[{'value': 'Not included yet', 'count': 1296}, {'value': 'Amidation', 'count': 593}, {'value': 'Free', 'count': 369}, {'value': 'Cyclization (Cys27 and Cys33)', 'count': 44}, {'value': 'Cyclization (Cys18 and Cys24)', 'count': 37}, {'value': 'Cyclization (Cys15 and Cys21)', 'count': 32}]

### `Anti-Gram-positive_amps.xlsx`

- 空序列：0；非标准氨基酸序列：70；完全重复（有效序列）：115
- `Sequence_Length` 与实际长度不一致：12
- 长度范围：2 / 20 / 101
- Linear/Cyclic/Branched：[{'value': 'Not included yet', 'count': 1431}, {'value': 'Linear', 'count': 848}, {'value': 'Cyclic', 'count': 447}, {'value': 'Cyclic (very possibly)', 'count': 2}, {'value': 'Branched', 'count': 2}, {'value': 'Cyclic (possibly)', 'count': 1}, {'value': 'stapled peptide', 'count': 1}, {'value': '', 'count': 1}]
- Stereochemistry 前几项：[{'value': 'Not included yet', 'count': 1431}, {'value': 'L', 'count': 1230}, {'value': 'D', 'count': 17}, {'value': 'Mixed (D-Leu9)', 'count': 3}, {'value': 'Mixed(D-Arg4, D-Arg7, D-Arg10, D-Arg21, D-Arg24)', 'count': 3}, {'value': 'Mixed(D-Phe)', 'count': 2}, {'value': 'Mixed(D-Ala)', 'count': 2}, {'value': 'Mixed(D-Pro8)', 'count': 2}]
- N 端修饰前几项：[{'value': 'Not included yet', 'count': 1432}, {'value': 'Free', 'count': 1202}, {'value': 'No specific N-terminal', 'count': 40}, {'value': 'Guanidation (Orn1 conjugated with N,N,N′,N′-tetramethylguanidino)', 'count': 7}, {'value': 'Cyclization (N termini to C termini)', 'count': 6}, {'value': 'Acylation (Gly1 conjugated with a palmitoyl group)', 'count': 5}]
- C 端修饰前几项：[{'value': 'Not included yet', 'count': 1432}, {'value': 'Amidation', 'count': 612}, {'value': 'Free', 'count': 382}, {'value': 'Cyclization (Cys27 and Cys33)', 'count': 44}, {'value': 'No specific C-terminal', 'count': 40}, {'value': 'Cyclization (Cys18 and Cys24)', 'count': 39}]

### `Antibacterial_amps.xlsx`

- 空序列：0；非标准氨基酸序列：1391；完全重复（有效序列）：3265
- `Sequence_Length` 与实际长度不一致：0
- 长度范围：1 / 20 / 101
- Linear/Cyclic/Branched：[{'value': '', 'count': 28702}]
- Stereochemistry 前几项：[{'value': '', 'count': 28702}]
- N 端修饰前几项：[{'value': '', 'count': 28702}]
- C 端修饰前几项：[{'value': '', 'count': 28702}]

### `specific_amps.xlsx`

- 空序列：0；非标准氨基酸序列：412；完全重复（有效序列）：19
- `Sequence_Length` 与实际长度不一致：22
- 长度范围：2 / 20 / 21
- Linear/Cyclic/Branched：[{'value': '', 'count': 6321}]
- Stereochemistry 前几项：[{'value': '', 'count': 5909}, {'value': 'L', 'count': 403}, {'value': 'L, cis', 'count': 2}, {'value': 'L, trans', 'count': 2}, {'value': 'L, cis(around the S₅-Pro8 peptide bond)', 'count': 1}, {'value': 'L, trans(around the S₅-Pro8 peptide bond)', 'count': 1}, {'value': 'Mixed (D-Pro8)', 'count': 1}, {'value': 'D', 'count': 1}]
- N 端修饰前几项：[{'value': '', 'count': 6321}]
- C 端修饰前几项：[{'value': '', 'count': 6321}]

### `natural_amps.xlsx`

- 空序列：0；非标准氨基酸序列：437；完全重复（有效序列）：558
- `Sequence_Length` 与实际长度不一致：0
- 长度范围：2 / 20.0 / 101
- Linear/Cyclic/Branched：[{'value': '', 'count': 13537}]
- Stereochemistry 前几项：[{'value': '', 'count': 13537}]
- N 端修饰前几项：[{'value': '', 'count': 13537}]
- C 端修饰前几项：[{'value': '', 'count': 13537}]

### `candidate_amps.xlsx`

- 空序列：0；非标准氨基酸序列：0；完全重复（有效序列）：19
- `Sequence_Length` 与实际长度不一致：0
- 长度范围：2 / 20 / 21
- Linear/Cyclic/Branched：[{'value': '', 'count': 5909}]
- Stereochemistry 前几项：[{'value': '', 'count': 5909}]
- N 端修饰前几项：[{'value': '', 'count': 5909}]
- C 端修饰前几项：[{'value': '', 'count': 5909}]

### `clinical_amps.xlsx`

- 空序列：17；非标准氨基酸序列：39；完全重复（有效序列）：3
- `Sequence_Length` 与实际长度不一致：0
- 长度范围：4 / 18.5 / 54
- Linear/Cyclic/Branched：[{'value': '', 'count': 96}]
- Stereochemistry 前几项：[{'value': '', 'count': 96}]
- N 端修饰前几项：[{'value': '', 'count': 96}]
- C 端修饰前几项：[{'value': '', 'count': 96}]

## 6. 补充检查

非标准字符分布、长度不一致示例、其它数据集与 `general_amps` 的重叠情况见本报告下文的补充数据质量检查。

## 7. 结论与对项目的含义

- **规模足够跑通**：`general_amps` 有 10951 条标准 AA 序列、10211 条唯一序列；严格线性游离端 2813 条，允许 C 端酰胺化 4096 条。
- **革兰氏阴性子集**：`Anti-Gram-_amps` 严格 249 条、扩展 716 条；与 general 的关系见上。
- **关键字段**：Sequence、Activity、Target_Organism、Hemolytic_activity、Cytotoxicity、修饰与构型字段齐全；但 Target_Organism 是自由文本，MIC 需要解析，不能直接当数值标签。
- **风险描述符**：溶血/毒性列是文本注释，覆盖率和格式不一致；本项目不应把它们直接当数值特征，必要时只做二分类/缺失标记，并在报告中说明。
- **修饰肽**：环化、分支、D-氨基酸、非标准残基、末端修饰数量不少，必须单列清单，不能静默丢弃或强行编码。
- **建议**：主训练集用严格线性游离端；扩展集（含 C 端酰胺化）作为数据规模/修饰敏感性实验；按序列簇划分 train/val/test。


## 补充数据质量检查

## 非标准字符分布（general_amps）

| 字符 | 次数 |
|---|---:|
| `"X"` (U+0058) | 1344 |
| `"Z"` (U+005A) | 376 |
| `"B"` (U+0042) | 54 |
| `"O"` (U+004F) | 38 |
| `"-"` (U+002D) | 35 |
| `","` (U+002C) | 19 |
| `"Φ"` (U+03A6) | 19 |
| `"U"` (U+0055) | 16 |
| `"J"` (U+004A) | 11 |
| `")"` (U+0029) | 7 |
| `"("` (U+0028) | 7 |
| `"2"` (U+0032) | 4 |
| `"Ⓧ"` (U+24CD) | 4 |
| `"4"` (U+0034) | 1 |
| `"]"` (U+005D) | 1 |
| `"["` (U+005B) | 1 |
| `"₃"` (U+2083) | 1 |
| `"Δ"` (U+0394) | 1 |
| `"="` (U+003D) | 1 |

示例序列：

- `DRAMP00244`: `XTPATPFTPAITEITAAVIAX`  (含 `X`)
- `DRAMP02393`: `GFFKKAWRKVKHAGRRVLDTAKGVGRHYVNNWLNRYRZ`  (含 `Z`)
- `DRAMP02394`: `GWFKKAWRKVKNAGRRVLKGVGIHYGVGLIZ`  (含 `Z`)
- `DRAMP02843`: `ILKKWPWWPWRRKX`  (含 `X`)
- `DRAMP02845`: `ICLKKWPWWPWRRCKX`  (含 `X`)
- `DRAMP02441`: `VXLFPVXLFP`  (含 `X`)
- `DRAMP03215`: `ZCRRLCYKQRCVTYCRGR`  (含 `Z`)
- `DRAMP04004`: `VSLFPVXLFP`  (含 `X`)
- `DRAMP00065`: `KKKKKKVACTWGNAATAAASGAVXGILGGPTGALAGAIWGVSQCASNNLHGMH`  (含 `X`)
- `DRAMP00082`: `TKYYGNGVYCNSKKCWVDWGQAAGGIGQTVVXGWLGGAIPGK`  (含 `X`)
- `DRAMP00083`: `KYYGNGVHXGKHSXTVDWGTAIGNIGNNAAANXATGXNAGG`  (含 `X`)
- `DRAMP00084`: `KYYGNGVTCGKHSXSVDWXKXT`  (含 `X`)

## Sequence_Length 不一致示例（general_amps）

- `DRAMP00423`: seq=`QKLCQRPSGTWSGVCGNNNACRNQCINLEKARHGSCNYVFPAHKCICYFPC` | 表中长度=50 | 实际=51 | linear=Cyclic | Nterm=Cyclization of a N-terminal glutamine (C
- `DRAMP04542`: seq=`IDWKKLLDAAKQIL` | 表中长度=6 | 实际=14 | linear=Not included yet | Nterm=Not included yet
- `DRAMP00424`: seq=`QKLCERSSGTWSGVCGNNNACKNQCINLEGARHGSCNYVFPYHRCICYFPC` | 表中长度=50 | 实际=51 | linear=Not included yet | Nterm=Not included yet
- `DRAMP01054`: seq=`QNICPRVNRIVTPCVAYGLGRAPIAPCCRALNDLRFVNTRNLRRAACRCLVGVVNRNPGLRRNPRFQNIPRDCRNTFVRPFWWRPRIQCGRINLTDKLIYL` | 表中长度=105 | 实际=101 | linear=Not included yet | Nterm=Not included yet
- `DRAMP01756`: seq=`MFTLKKSLLLLFFLGTNISLSLCEEERDADQEERRDDPEERDVEVEKRFLFPIASMLGKVLGK` | 表中长度=65 | 实际=63 | linear=Not included yet | Nterm=Not included yet
- `DRAMP04210`: seq=`GIGKHVGKALKGLKGLLKGLGES` | 表中长度=24 | 实际=23 | linear=Not included yet | Nterm=Not included yet
- `DRAMP02929`: seq=`GQALNKLMPKIVSAIIYMIGQPNAGVTFLGHQCLVESTRQPDGFYTAKMWCTSWTSDNPIVGEGRSRVELEALKGSIRNFVQTASDYKKFTIEEVEDWIAS` | 表中长度=102 | 实际=101 | linear=Not included yet | Nterm=Not included yet
- `DRAMP18456`: seq=`FSLIPSAIGGLISA` | 表中长度=18 | 实际=14 | linear=Not included yet | Nterm=Not included yet
- `DRAMP18589`: seq=`GWLDVAKKIGKAAFNVAKNFLFNKAVNFAAKGIKKAVDLWG` | 表中长度=42 | 实际=41 | linear=Not included yet | Nterm=Not included yet
- `DRAMP18590`: seq=`GWLDVAKKIGKAAFNVAKNFL-SPACER-LFNKAVNFAAKGIKKAVDLWG` | 表中长度=42 | 实际=50 | linear=Not included yet | Nterm=Not included yet
- `DRAMP18591`: seq=`GWLDVAKKIGKAAFNVAKNFL-SPACER-LFNKAVNFAAKGIKKAVDLWG` | 表中长度=42 | 实际=50 | linear=Not included yet | Nterm=Not included yet
- `DRAMP20769`: seq=`DAECEICKFVIQQVEAFIESNHSQAEIQKELNKLCSSVPSIFTQTCLSIARMVPYIIKKLEEHNSPGQVCQGLHLCKSS` | 表中长度=78 | 实际=79 | linear=Not included yet | Nterm=Not included yet
- `DRAMP20862`: seq=`RRGKDSGGPKMGRKNSKGGWRGRPGSGRPGFGSGI` | 表中长度=39 | 实际=35 | linear=Linear | Nterm=Free
- `DRAMP20863`: seq=`KIRTRRGKDSGGPKMGRKNSKGGWRGRPGSGSRPGFGSGI` | 表中长度=42 | 实际=40 | linear=Linear | Nterm=Free
- `DRAMP20865`: seq=`(RRWQWR)2-K-(AHX)` | 表中长度=14 | 实际=17 | linear=Branched | Nterm=Free

共 117 条不一致。

## 其它数据集与 general 的重叠

| 文件 | 唯一序列 | 与 general 重叠 | 新增序列 |
|---|---:|---:|---:|
| `natural_amps.xlsx` | 12916 | 4782 | 8134 |
| `specific_amps.xlsx` | 6200 | 0 | 6200 |
| `candidate_amps.xlsx` | 5890 | 0 | 5890 |
| `Antibacterial_amps.xlsx` | 25312 | 5842 | 19470 |
| `clinical_amps.xlsx` | 53 | 15 | 38 |

## 革兰氏阴性关键词覆盖

`general_amps` 的 `Target_Organism` 中命中常见革兰氏阴性菌关键词的行数：**2713**。

> 关键词命中只是文本线索，不等于标准化活性标签；正式标签仍以 `Anti-Gram-_amps` 文件成员或解析后的 MIC + 菌种为准。
