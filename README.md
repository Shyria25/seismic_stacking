# seismic_stacking

**课程选题：《噪声相关性对地震同相叠加去噪效果的影响》**

地学信息智能处理导论 · 信号分析与算法实验

这个项目在可控的合成地震道集上研究三个问题。

1. **叠加道数相同，为什么选到不同的道，降噪收益会不同？**
2. **能否用旧噪声窗估计的道间协方差，预测新道集上的收益和选道排序？**
3. **反射还有剩余时差时，降噪更多的方案是否还会给出更接近真实反射的波形？**

项目实现的是**等权同相叠加**。变化的是噪声的道间结构、进入叠加的道，以及反射对齐的程度。各阶段的合成数据与指标均由脚本生成。

## 主要结果

| 实验对照 | 结果 |
|---|---|
| 反射已对齐，噪声相关长度为 15 m | 同样叠加 16 道，连续取道获得 **7.52 dB**，隔道取样获得 **10.95 dB** |
| 旧噪声参考窗遇到外侧道共有的干扰 | 预测隔道取样领先 **3.44 dB**，独立验证却发现连续取道领先 **1.85 dB** |
| 噪声保持不变，最大剩余时差为 8 ms | 隔道取样仍多降约 **3.40 dB** 的噪声，但反射峰值只保留 **86.5%**，总归一化 RMS 误差为 **54.5%**。连续取道分别为 **99.6%** 和 **37.7%** |

![左图比较背景噪声压制量，中图显示反射峰值保留率，右图展示总误差如何随着剩余时差增加而反转](results/alignment/01_alignment_tradeoff.png)

## 运行和复现

验证环境为 Python 3.14.0、NumPy 2.5.5、Matplotlib 3.11.2。Windows PowerShell 中进入项目目录，首次运行可执行：

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

已有项目虚拟环境时直接使用它。按顺序运行：

```powershell
.\.venv\Scripts\python.exe stacking_baseline.py
.\.venv\Scripts\python.exe stacking_experiment.py
.\.venv\Scripts\python.exe stacking_noise_drift.py
.\.venv\Scripts\python.exe stacking_alignment.py
```

第一个脚本输出 1、4、16 道的独立噪声功率比。后三个脚本默认依次写入 [results](results)、[results/noise_drift](results/noise_drift) 和 [results/alignment](results/alignment)。各脚本使用固定随机种子。希望保留仓库里的图表时，可用 `--output-dir` 将复跑结果写入已忽略的目录，例如：

```powershell
.\.venv\Scripts\python.exe stacking_alignment.py --output-dir scratch/alignment
```

## 核心原理

一条记录可写成信号 $s_i(t)$ 加噪声 $n_i(t)$。叠加针对同一个时间样点，对参与计算的 $N$ 道取平均。反射已经对齐且各道波形相同时，平均后仍得到原反射。噪声是否减弱，取决于不同道的噪声会不会一起变化。

设选中各道的噪声协方差矩阵为 $\Sigma$，等权叠加的剩余噪声功率为

$$
P_{\mathrm{stack}}=\frac{\mathbf{1}^{\mathsf T}\Sigma\mathbf{1}}{N^2}
=\frac{1}{N^2}\sum_{i=1}^{N}\sum_{j=1}^{N}\Sigma_{ij}.
$$

单道参考功率取协方差矩阵对角元素的平均。以 $10\log_{10}(P_{\mathrm{input}}/P_{\mathrm{stack}})$ 计算噪声功率下降量。完全对齐的实验里信号保持不变，此时它也等于信噪比增益。每道噪声独立且方差相同时，平均后剩下 $1/N$ 的噪声功率。各道共享的同一干扰则会随平均留下。

协方差在这里用来**预测已选各道取平均后的噪声功率**。实际叠加始终等权。合成波形的干净反射只用作评价参考，可以直接量出噪声残留和反射形变。

## 第一阶段 · 噪声相关性与固定道数的选道对照

模拟的反射是中心在 0.8 s 的 25 Hz Ricker 子波，采样间隔为 2 ms。单道噪声标准差为 0.24。先用独立噪声、部分共有噪声和完全共有噪声验证基线。完全独立时，16 道叠加得到约 **12.04 dB** 的增益。完全共有时，增益为 **0 dB**。

再模拟 46 条间距为 10 m 的道，令两道之间的相关系数按距离 $d$ 作指数衰减 $\exp(-d/L)$，分别取 $L=15$ m 和 $L=60$ m。对比中部连续 16 道和每隔 3 个道号取一道得到的 16 道，两种方案的中心相同，覆盖跨度分别为 150 m 和 450 m。

最后分别用 8、32、256、1024 个噪声样点估计协方差，再到独立生成的含噪道集验证。每种相关长度重复 240 次。以 15 m 条件为例，训练窗由 8 点增到 1024 点时，两种方案**增益差**的预测平均绝对误差从 **2.32 dB** 降到 **0.27 dB**。

- [基线增益](results/01_baseline_gain.png) · [道间相关矩阵和等道数对比](results/02_spatial_selection.png)
- [同一验证道集的叠加波形](results/03_heldout_waveforms.png) · [独立预测验证](results/04_prediction_validation.png)
- [基线数据](results/baseline_gain.csv) · [预测汇总](results/prediction_summary.csv) · [逐次试验](results/prediction_trials.csv)

## 第二阶段 · 噪声结构变化与预测失效

参考噪声窗固定在相关长度为 15 m 的条件。目标道集分别保留该结构、将整体相关长度增到 60 m，或在保持背景相关长度不变时给外侧道加入共有干扰。每个条件做 240 次配对验证。改变相关结构时，各道噪声总方差保持相同。

外侧共享干扰的空间加载系数为 $a_i=\sqrt{p}\,g_i$。$g_i$ 在距排列中心 80 m 内为 0，130 m 及以上为 1，中间线性过渡。每道噪声按 $n_i=\sqrt{1-a_i^2}z_i+a_i u$ 生成。$z_i$ 是原空间相关背景，$u$ 是独立于背景的共用波形，两者方差相等。主实验在外侧最强位置取 $p=0.70$。

| 目标噪声结构 | 旧模型预测的增益差 | 独立验证的增益差 |
|---|---:|---:|
| 与参考一致 | +3.44 dB | +3.44 dB |
| 整体相关范围变长 | +3.44 dB | +3.40 dB |
| 外侧道出现共享干扰 | +3.44 dB | −1.85 dB |

增益差定义为**隔道取样减去连续取道**。整体相关范围变长时，两种选道的单独增益分别被高估约 4.41 dB 和 4.45 dB，排序却保持正确。外侧共享干扰时，旧参考在 240 次验证中全部排反。改用与目标状态相同的独立纯噪声窗重新估计协方差，32 点时排序正确率升至 **93.3%**，256 点时本次试验全部排对，增益差预测的平均绝对误差由 **5.29 dB** 降至 **0.39 dB**。

- [预测偏差与排序反转](results/noise_drift/01_drift_and_predictions.png)
- [目标噪声窗重新估计](results/noise_drift/02_local_recalibration.png) · [共享功率比例扫描](results/noise_drift/03_coherence_crossover.png)
- [汇总](results/noise_drift/drift_summary.csv) · [逐次试验](results/noise_drift/drift_trials.csv) · [参数扫描](results/noise_drift/coherence_sweep.csv)

## 第三阶段 · 剩余时差与反射保真

恢复 15 m 的空间相关噪声模型，两种方案仍各取 16 道。对每次试验在所有延时条件下使用**同一份噪声**。只改变干净反射的到时：延时从阵列中心向外按距离平方增加，最大外道时差扫描 0–24 ms，步长 0.5 ms。这是一个受控的剩余时差模型，用来模拟校正后仍有误差的情形。子波直接在平移后的时间上求值，允许亚采样点时移。

三项指标都在反射中心前后各 80 ms 的固定窗口内计算。每个延时条件使用 240 次配对噪声实现：

- **噪声功率下降量**只看噪声分量，仍用单道参考功率与叠加后功率的比值。
- **反射峰值保留率**用纯反射叠加波形的最大绝对振幅除以干净对齐反射的最大绝对振幅。
- **总归一化 RMS 误差（NRMSE）**将实际含噪叠加波形与干净对齐反射比较。先把时间样点和试验上的平方误差取平均，再除以干净反射的均方功率并开方。

对零均值噪声，理论总均方误差等于**因时差造成的反射形变误差**加上**叠加后的噪声功率**。两项的取舍会改变选道结论：

| 最大外道时差 | 连续取道峰值保留 | 隔道取样峰值保留 | 连续取道总 NRMSE | 隔道取样总 NRMSE |
|---|---:|---:|---:|---:|
| 0 ms | 100.0% | 100.0% | 37.3% | **25.2%** |
| 8 ms | 99.6% | 86.5% | **37.7%** | 54.5% |

在这套参数下，两种方法的理论总误差在约 **4.28 ms** 处相等。这个数值来自相邻扫描点之间的线性插值，随子波、噪声强度、道集几何和剩余时差分布而变。

- [降噪与反射保真对照](results/alignment/01_alignment_tradeoff.png) · [8 ms 条件下的反射波形](results/alignment/02_reflection_distortion.png)
- [时差扫描数据](results/alignment/alignment_summary.csv) · [波形数据](results/alignment/alignment_waveforms.csv)

## 文件组织

| 文件 | 职责 |
|---|---|
| `stacking_baseline.py` | 独立噪声叠加的最小实验 |
| `stacking_experiment.py` | 公用子波与指标、基线、选道和独立验证 |
| `stacking_noise_drift.py` | 噪声结构迁移和目标区段重新估计 |
| `stacking_alignment.py` | 剩余时差、噪声压制量和波形保真 |
| `requirements.txt` | 本次验证使用的直接依赖版本 |
| `results/` | 可在 GitHub 直接查看的图和 CSV，可由上述脚本复现 |

## 适用范围与后续空间

这些结果来自**合成道集**。噪声在时间上为独立样本，空间结构受控。目标区段重新估计的实验假设能取得一段有代表性的纯噪声。剩余时差由几何位置和给定公式生成，完整的 CMP 合成与 NMO 校正可以作为下一阶段，用于研究速度设置偏差如何产生这些时差。实测迁移、协方差加权叠加和选道优化也都可以沿用当前的等权基线作对照。

## 参考

- 《地学信息智能处理导论》第四章，地学弹性波数据处理与分析基础。课程材料提供叠加去噪的背景。
- Tyapkin, Y., & Ursin, B. (2005). *Optimum stacking of seismic records with irregular noise*. Journal of Geophysics and Engineering, 2(3), 177–187. [DOI](https://doi.org/10.1088/1742-2132/2/3/001)。关于加权叠加的延伸阅读。
