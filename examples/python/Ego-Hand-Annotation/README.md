# NVIDIA 第一视角视频的左右手框标注

从 NVIDIA PhysicalAI Human-1M-100K 取七个主视角片段，用 VLM 检测**相机佩戴者**的左手和右手。每段 12 秒、原预览 30 FPS，每 0.5 秒取一张（第 0、15、…、345 帧），每段 24 张。网页可逐帧开关预测框，也可跳回视频对照。原始分片与模型权重保存在仓库外。Git 中的离线包保留了本次两组实验的查看结果。

## 快速回放

本机已配置登录后启动的验收服务。可以直接打开[白手套整枝第 345 帧](http://127.0.0.1:8873/official-vs-vlx/?clip=demo_018_1b8cad25_main&frame=345)、[封箱第 0 帧](http://127.0.0.1:8873/official-vs-vlx/?clip=demo_009_5db6c694_main&frame=0)或[候选框消融页](http://127.0.0.1:8873/vlx-seek-ablation-2fps/)。如本机服务已停止，运行 `systemctl --user start ultralytics-ego-review.service`。

换电脑时先检出实验分支。已有此分支的工作目录可直接使用。

```bash
git clone --branch demo/ego-gloved-hands --single-branch https://github.com/FZAbiding/ultralytics-vlm.git ultralytics-vlm-ego
cd ultralytics-vlm-ego
```

从仓库根目录执行下面三行，再打开上面的链接。`127.0.0.1` 指运行服务的电脑。回放只需 Python 3；也可以用系统解压工具解包，在浏览器中打开 `official-vs-vlx/index.html`。

```bash
review_dir="$HOME/.cache/ultralytics-ego-hand-review"
python3 -m zipfile -e examples/python/Ego-Hand-Annotation/hand-review.zip "$review_dir"
python3 -m http.server 8873 --bind 127.0.0.1 --directory "$review_dir"
```

[离线结果包](hand-review.zip)约 23 MB，包含两个交互页面、两份逐帧标注和指标 JSON、共用的 168 张原始输入 JPEG、7 段预览 MP4，以及记录输入和权重 SHA-256 的 `vlx-seek-ablation-2fps/run-manifest.json`。解压后可断网播放、拖动时间轴、叠加 GT 框和检查原视频。

![封箱第 0 帧，左栏为 NVIDIA 关节投影，中栏 VLM1 交换了左右手，右栏 VLX-Seek 匹配了两只手](carton-comparison.jpg)

图中封箱帧的同侧 IoU 从左手到右手分别为 VLM1 的 **0.00 / 0.00**、VLX-Seek 的 **0.64 / 0.58**。白手套第 345 帧两种模型也给出了相反的侧别；该片段缺少相机内参，适合目视对照。

## 重新运行实验

从仓库根目录执行。已有本机两个 mamba 环境的情况下，只需使用一个新的输出目录运行下面的脚本。复跑需要可用的 Ultralytics Platform key、VLX-Seek 源码和权重，以及能容纳 10B BF16 模型的 GPU。新机器按后面的“环境和数据”“Ultralytics VLM1 官方路径”和“VLX-Seek 候选框消融”准备这些依赖。

```bash
run_dir="$HOME/datasets/ego-hands-rerun"
bash examples/python/Ego-Hand-Annotation/reproduce.sh "$run_dir"
python3 -m http.server 8874 --bind 127.0.0.1 --directory "$run_dir"
```

脚本校验视频并抽帧，运行官方公交示例和 168 帧 VLM1 推理，每帧生成一次 WeDetect 候选，再分别执行 K=100、K=25 的 VLX 推理，最后生成两份报告并测量耗时。同一目录重跑会复用成功响应、候选框和已完成的计时。换提示词或权重时使用新的目录。默认源码在 `$HOME/src/VLX-Seek`，权重在 `/var/tmp/$(id -un)-vlx-seek`；可通过 `VLX_SRC`、`VLX_WEIGHTS` 指定实际位置。

- [新跑的双模型对比](http://127.0.0.1:8874/official-vs-vlx/?clip=demo_018_1b8cad25_main&frame=345)使用 115 个可评帧的 NVIDIA 姿态投影框。完整运行应各有 168 个模型响应。托管的 `vlm-4b` 由平台更新，历史预测以 Git 离线包为准。
- [新跑的 VLX 候选数消融](http://127.0.0.1:8874/vlx-seek-ablation-2fps/)固定权重、输入、提示词和解码，只改变可选候选框的数量。两组在同一批 14 张目视估标帧上评分。若该输出目录已有 Qwen 基线报告，页面还会显示第三组对照。

## Git 与源码版本

实验在本仓库的独立 worktree、分支 `demo/ego-gloved-hands` 上开发并提交到 [PR #1](https://github.com/FZAbiding/ultralytics-vlm/pull/1)。`60a663471` 引入 K=100/25 消融，`0b2a41f5d` 加入官方模型和 NVIDIA 关节评估，`ac7953c97` 标明投影 GT 框。外部 VLX-Seek 保持独立仓库，以 `PYTHONPATH` 导入固定提交 `991efe35c7f7bfc89530dabd5656ee429a950512` 的推理实现。在新机器上可以这样取得同一版本：

```bash
git clone https://github.com/FZAbiding/VLX-Seek.git "$HOME/src/VLX-Seek"
git -C "$HOME/src/VLX-Seek" switch --detach 991efe35c7f7bfc89530dabd5656ee429a950512
```

## 评估片段

| NVIDIA 片段 | 场景                           | 原 episode 起点 | 预览尺寸  |
| ----------- | ------------------------------ | --------------- | --------- |
| demo_013    | 电路板装配，灰色手套和电动工具 | 24.5 秒         | 720 × 450 |
| demo_018    | 黄瓜整枝，白色手套和枝叶遮挡   | 7 秒            | 720 × 406 |
| demo_008    | 万用表测量，裸手对照           | 28 秒           | 720 × 450 |
| demo_004    | 打磨牙冠，近距离工具操作       | 75 秒           | 720 × 450 |
| demo_001    | 缝制蕾丝，机台旁的双手         | 69 秒           | 720 × 406 |
| demo_009    | 封装纸箱，纸箱遮挡             | 165.5 秒        | 720 × 406 |
| demo_012    | 采摘番茄，枝叶遮挡             | 48 秒           | 720 × 406 |

手套类型根据画面判断。七个 MP4 共 11,306,477 字节。脚本固定数据版本、文件及 SHA-256，按原始预览分辨率抽帧。片段由 NVIDIA 提供，使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，派生图像为抽帧及预测框叠加。[数据集与许可](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/tree/7e312e654818d1e0d3ebec3b78e50ee833b429f8)

## 环境和数据

从仓库根目录执行。以下命令基于 Linux x86-64。

```bash
mamba create -y -n ultralytics-vlm-ego -c conda-forge python=3.11 requests pillow ffmpeg numpy pyarrow
mamba activate ultralytics-vlm-ego
cd examples/python/Ego-Hand-Annotation
python demo.py prepare
```

默认输出目录为 `~/datasets/ultralytics-ego-hands`。可在每条 `demo.py` 命令后传入相同的 `--root PATH`。

## Ultralytics VLM1 官方路径

官方文档使用托管模型 `vlm-4b`，通过 multipart 请求提交单张图片和类别名称。准备好有预测权限的 Ultralytics Platform key 后，在当前终端输入。程序也能读取本机 `yolo login` 保存的 key 或仅含 key 的 `~/.config/ultralytics-vlm/api-key`。[官方预测示例](https://docs.ultralytics.com/platform/api/#run-an-annotation-model) · [获取 API key](https://docs.ultralytics.com/platform/account/api-keys/)

```bash
read -rsp 'Ultralytics Platform key: ' ULTRALYTICS_API_KEY && echo
export ULTRALYTICS_API_KEY
python demo.py smoke
python demo.py annotate
```

`smoke` 使用仓库自带的公交图及官方示例类别 `person`、`bus`，检查两类均有检测。随后 `annotate` 上传 168 张采样帧，用两个描述性类别检测佩戴者左右手。每帧成功响应写入模型自己的 `raw/` 目录。HTTP 401 时检查 key。若 403 带有 Vercel 网关验证提示，或遇到 429、503，程序会有限次等待重试；恢复后重跑将复用已验证的响应。调整提示词或模型版本时使用新的输出目录并重新执行 `prepare`。

## 官方 VLM1 4B 与 VLX-Seek 的同帧评估

两种模型接收相同 JPEG 和相同解剖学左右手提示词。VLX-Seek 采用官方 1.5-10B 权重和 WeDetect-Uni 的前 100 个候选。NVIDIA 提供每手 21 个相机坐标系 3D 关节、跟踪有效位和逐集相机参数。评估使用关节投影的紧外接框。它衡量对骨架的定位，手套轮廓和遮挡区域没有人工框或分割真值。文末的 14 帧目视估标只用于先前的候选框实验。[NVIDIA 字段说明](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/blob/7e312e654818d1e0d3ebec3b78e50ee833b429f8/SCHEMA.md)

`pose_sources.json` 记录每个片段的完整 episode ID、分片路径、SHA-256、相机内参和投影方法。按任务文本、帧数、task_index 和 episode_index 匹配，使用每个相机的视频起点核查原始 RGB。168 个对应帧缩小为 96 × 60 灰度图后，每帧的平均绝对亮度误差均小于 2.4/255。数据中的相机模型名称为空。三组 6 参数标定按 Double Sphere 投影，两组零畸变 8 参数按针孔模型投影，经叠图核查。白手套黄瓜整枝和采摘番茄缺少相机内参，保留定性展示。

以下命令从本示例目录运行。完成 `prepare`、官方 `annotate` 和下文 VLX 的 `proposals`、`infer` 后，可直接生成双模型报告。脚本按需下载并校验计分片段的 Parquet，仅使用实际返回的预测。两个模型都按同一范围完整返回后，才能比较相应成绩。

```bash
PYTHONPATH="$HOME/src/VLX-Seek" LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  mamba run -n vlx-seek-ego python pose_comparison.py timing --weights /var/tmp/xense-vlx-seek
mamba run -n ultralytics-vlm-ego python pose_comparison.py report
python -m http.server 8873 --bind 127.0.0.1 --directory "$HOME/datasets/ultralytics-ego-hands"
```

打开本机三栏页 `http://127.0.0.1:8873/official-vs-vlx/`。左栏的青色、橙色圆点分别表示佩戴者左手、右手的 21 个投影关节点（手腕和五指）。白色虚线 GT 框包住同一只手的全部关节点；可在右侧两幅预测图上开关同一个 GT 框，对照彩色实线预测框。缺少主相机内参的片段会显示“无 2D GT 框”。可播放、拖动、用方向键逐帧，或点“下一处差异”跳到同侧 IoU 0.5 判定不同的帧。`annotations.json` 含逐帧像素关节和预测，`metrics.json` 含汇总。

### 实测结果

两个模型均完成 7 段、168 帧，共返回 337 个 VLM1 框、333 个 VLX-Seek 框。计分要求两只手都被跟踪且各有 21 个有效画内关节。下表采用同侧 IoU ≥ 0.5；同侧最佳 IoU 对漏检计零。关节覆盖率取同侧单个预测框最多包含的参考关节比例。双手互换指两个侧别均只在交换标签后才达到 IoU 阈值。

| 范围            | 模型                | 命中 / 参考手 | 精确率 | 召回率 | 平均 IoU | 关节覆盖率 | 双手互换 |
| --------------- | ------------------- | ------------- | ------ | ------ | -------- | ---------- | -------- |
| 全部可评 115 帧 | Ultralytics VLM1 4B | 122/230       | 53.0%  | 53.0%  | 0.394    | 60.1%      | 27 帧    |
| 全部可评 115 帧 | VLX-Seek 1.5-10B    | 174/230       | 75.7%  | 75.7%  | 0.557    | 95.3%      | 1 帧     |
| 灰手套 23 帧    | Ultralytics VLM1 4B | 23/46         | 50.0%  | 50.0%  | 0.444    | 83.9%      | 2 帧     |
| 灰手套 23 帧    | VLX-Seek 1.5-10B    | 28/46         | 60.9%  | 60.9%  | 0.485    | 93.6%      | 0 帧     |

在每段的第 75、255 帧共 14 张相同输入上，VLM1 成功请求往返中位数为 **1.23 秒/帧**，未计限流等待。RTX 4090 上的 VLX-Seek 中位数为 **1.50 秒/帧**，计入官方 WeDetect-Uni 候选生成和已加载 VLX 模型的选择，用首帧分别预热。单独看云端返回的服务端推理时间，168 帧中位数为 234 毫秒。

演示时可以对照灰手套装配第 165 帧，VLM1 左右手同侧 IoU 均为 0，VLX-Seek 为 0.61 和 0.54。再看第 75 帧，右手 IoU 分别为 0.52 和 0.22。白手套整枝可用于观察遮挡与侧别，定量手套结果只覆盖灰手套这一段。

## 本地对照模型

Qwen3-VL-4B-Instruct 支持本地视觉定位。以下配置使用 CPU，可在显卡被其他任务占用时运行。语言权重与视觉编码器合计 2,951,255,968 字节。两者都需要。[Qwen 官方权重](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266)

```bash
mamba install -y -n ultralytics-vlm-ego -c conda-forge 'llama.cpp=12418=cpu*'
weights="$HOME/.cache/ultralytics-ego-hands/checkpoints"
mkdir -p "$weights"
(
  set -e
  cd "$weights"
  repo=https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/1cd86afb9a95c410a6038ab3b40d8b578c892266
  for f in Qwen3VL-4B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf; do
    if [ ! -f "$f" ]; then
      curl -fL --retry 3 -C - -o "$f.part" "$repo/$f"
      mv "$f.part" "$f"
    fi
  done
  sha256sum -c <<'SUMS'
66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a  Qwen3VL-4B-Instruct-Q4_K_M.gguf
30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d  mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf
SUMS
) && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 llama-server \
  -m "$weights/Qwen3VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$weights/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" \
  --alias Qwen3-VL-4B-Instruct-Q4_K_M --host 127.0.0.1 --port 8097 -t 8 -tb 12 -np 1 -c 4096
```

在第二个终端激活同一环境，进入本示例目录并执行。该命令先验证公交图，再运行左右手定位。生成的网页可离线打开，关闭推理服务后仍可查看。

```bash
python demo.py annotate --model Qwen3-VL-4B-Instruct-Q4_K_M
xdg-open ~/datasets/ultralytics-ego-hands/Qwen3-VL-4B-Instruct-Q4_K_M-2fps/index.html
```

## VLX-Seek 候选框消融

在同一组 168 张 JPEG 上比较 Qwen 的既有预测和 VLX-Seek 1.5-10B。两次 VLX 推理使用相同的 BF16 模型、类别提示词、贪心解码和 WeDetect 候选框排序。默认组最多取前 100 个，消融组只取前 25 个。Qwen 使用另一套权重、量化和推理流程，作为独立基线。[VLX-Seek 推理说明](https://github.com/om-ai-lab/VLX-Seek/blob/main/docs/inference.md)

在本机为 NVIDIA RTX 4090 部署，Python 3.12，CUDA 12.8 版 PyTorch。下面的 FlashAttention wheel 来自官方发行页，适用于这个 Linux x86-64 环境，需要系统 CUDA 13 运行库。输入使用前文 `prepare` 抽取的 JPEG。如需第三栏 Qwen 对照，先按上节生成 Qwen 预测。

```bash
mamba create -y -n vlx-seek-ego -c conda-forge python=3.12 pip
mamba activate vlx-seek-ego
python -m pip install torch==2.10.0 torchvision==0.25.0 transformers==5.13.0 timm==1.0.9 einops==0.6.1 accelerate==1.4.0 opencv-python-headless==5.1.0.95 requests pillow
python -m pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$HOME/src/VLX-Seek"
weights="/var/tmp/$USER-vlx-seek"
hf download omlab/VLX-Seek-1.5-10B --revision dd327bfb5866273e7c80e049ed7e14dff3e2a847 --local-dir "$weights/VLX-Seek-1.5-10B"
hf download fushh7/WeDetect wedetect_base_uni.pth --revision 3b9d0670cbf300d0b48f900ae87a6c4785d88939 --local-dir "$weights"
python vlx_ablation.py proposals --weights "$weights"
python vlx_ablation.py infer --weights "$weights"
python vlx_ablation.py report
```

从示例目录执行上述 Python 命令。本轮使用本地 VLX-Seek 源码提交 `991efe35c7f7bfc89530dabd5656ee429a950512`、官方 `load_wedetect_proposals` 和 `VLXSeekWorker.detect`。两个权重文件合计 20.47 GB。候选框按 WeDetect 的 NMS 置信度顺序缓存；正面积过滤后单帧可少于 100 个。每组原始回答、所选候选编号及像素框保存在 `vlx-seek-ablation-2fps/raw/`。再次运行会复用已经完成的逐帧结果；变更模型、权重、提示词或采样数据时使用新的结果目录。

`vlx-seek-ablation-2fps/index.html` 同步显示三组结果，`metrics.json` 保存各片段框数和小样本评估。参考样本固定取每段第 75、255 帧（2.5、8.5 秒），可勾选“参考框”对照白色虚线。`reference_boxes.json` 中 27 个框由助手在查看本轮 VLX 输出前从原图逐个目视估标，属于单次近似参考。按左右手同类且 IoU ≥ 0.5 计为命中，同类重复框计误检。平均 IoU 在每只可见参考手上取最佳同类预测，没有同类预测计零。两段戴手套视频另有 `gloved_reference_subset` 统计。全量 168 帧的框数表示输出数量。

### 配对结果

| 模型                      | 全部 168 帧的框数 | 参考手命中数 | 精确率 | 召回率 | 平均参考 IoU | 手套子集命中 |
| ------------------------- | ----------------: | -----------: | -----: | -----: | -----------: | -----------: |
| Qwen3-VL-4B Q4_K_M        |               334 |        23/27 |  85.2% |  85.2% |        0.673 |          8/8 |
| VLX-Seek，最多 100 个候选 |               333 |        24/27 |  88.9% |  88.9% |        0.756 |          7/8 |
| VLX-Seek，最多 25 个候选  |               330 |        22/27 |  81.5% |  81.5% |        0.732 |          7/8 |

候选数从 100 减到 25 时，参考手的候选覆盖由 27/27 降到 24/27，模型最后少命中 2 只。封箱第 255 帧的右手 IoU 从 0.80 降到 0.21。戴手套的 4 张参考帧中，两个 VLX 设置都在装配电路板第 75 帧的右手上低于 IoU 0.5。黄瓜整枝第 330 帧是参考子集以外的目视案例，Qwen 左右互换，两组 VLX 都选对左右。上述命中率仅描述这 14 张参考帧。

## Agent 工作流与验收

1. 运行 `prepare`，核对七段视频摘要和 `frames-2fps/<clip>/000.jpg` 至 `345.jpg`（文件名为原视频帧号，步长 15）。对新片段以画面确认手套，元数据中的 `has_wrist` 指腕部相机。
2. 记录模型、数据版本和提示词。执行 `smoke` 并查看 `raw/bus-000.json`。官方 API 需要鉴权，本地对照需要运行中的 llama-server。分别记录两种模型的运行状态。
3. 执行 `annotate`。在 `<model>-2fps/annotations.json` 检查 168 条记录。每条含片段帧号、片段秒数、原 episode 秒数、图像尺寸及零个或多个 `left_hand` / `right_hand` 像素框，顺序为 `[xmin, ymin, xmax, ymax]`，原点在左上角。Qwen 的 0–1000 坐标按各帧宽高分别换算。原始响应保留在 `raw/`。
4. 打开对应模型的 `index.html`，关闭和打开叠加框，检查手指、手腕边界、遮挡、出画和手持工具。左右以佩戴者身体为准。记录错误帧和原因，定位到 `clip + frame`；只有采样帧有预测，无插值框。

## 本轮实跑记录 · 2 帧/秒

七段共 168 张采样图，来源均为已下载的 NVIDIA 预览。36 张整数秒图与上轮输入逐字节一致，复用同一提示词和模型下的原始预测；另外 132 张在本地完成 Qwen 推理。共得到 166 个左手框、168 个右手框。采摘番茄第 15、75 帧只返回右手框。封箱第 165 帧的框包含大段前臂，训练前应复核。

用 FFmpeg 独立定位每段的 0.5、8.5 和 11.5 秒，21 张图的解码像素与抽帧结果一致。Chromium 在本地文件及 HTTP 两种方式下遍历了 168 个位置，并验证了黄瓜整枝的前进按钮从第 240 帧（8 秒）跳到第 255 帧（8.5 秒）。

## 首轮实跑记录 · 1 帧/秒

- 官方 `vlm-4b` 公交图请求到达预测服务，返回 HTTP 401。此次运行缺少 Platform key，官方模型的公交图和手部预测均待验证。
- 本地对照使用 Qwen3-VL-4B-Instruct Q4_K_M 和 Q8_0 视觉编码器，CPU 推理。公交图返回 4 个人框和 1 个公交车框。三段视频各完成 12 帧，每段返回 12 个左手框和 12 个右手框。所有框坐标均落在对应画面内。
- 人工查看 36 张叠加图发现 `demo_018` 第 330 帧（片段 11 秒，原 episode 18 秒）左右手互换。按手臂走向复核，左手框应为 `[322.56, 96.63, 375.84, 165.65]`，右手框应为 `[401.04, 218.43, 466.56, 299.63]`。`demo_013` 第 30 帧右手握住电动工具，手框内含部分工具。原始输出保留，未用人工框计算 mAP。
- Chromium 验证了本地文件和 HTTP 两种打开方式、3 段视频的 36 次帧切换、原图加载与叠加开关。筛选阶段保存了 15 段主视角预览和元数据，共 19,268,620 字节；首轮从中使用了三段。
