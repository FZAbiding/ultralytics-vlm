# NVIDIA 第一视角视频的左右手框标注

从 NVIDIA PhysicalAI Human-1M-100K 取七个主视角片段，用 VLM 检测**相机佩戴者**的左手和右手。每段 12 秒、原预览 30 FPS，每 0.5 秒取一张（第 0、15、…、345 帧），每段 24 张。网页可逐帧开关预测框，也可跳回视频对照。数据与权重保存在仓库外。

| NVIDIA 片段 | 场景                           | 原 episode 起点 | 预览尺寸  |
| ----------- | ------------------------------ | --------------- | --------- |
| demo_013    | 电路板装配，灰色手套和电动工具 | 24.5 秒         | 720 × 450 |
| demo_018    | 黄瓜整枝，白色手套和枝叶遮挡   | 7 秒            | 720 × 406 |
| demo_008    | 万用表测量，裸手对照           | 28 秒           | 720 × 450 |
| demo_004    | 打磨牙冠，近距离工具操作       | 75 秒           | 720 × 450 |
| demo_001    | 缝制蕾丝，机台旁的双手         | 69 秒           | 720 × 406 |
| demo_009    | 封装纸箱，纸箱遮挡             | 165.5 秒        | 720 × 406 |
| demo_012    | 采摘番茄，枝叶遮挡             | 48 秒           | 720 × 406 |

手套类型根据画面判断。七个 MP4 共 11,306,477 字节。脚本固定数据版本、文件及 SHA-256，按原始预览分辨率抽帧。片段由 NVIDIA 提供，使用 CC BY 4.0，派生图像为抽帧及预测框叠加。[数据集与许可](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/tree/7e312e654818d1e0d3ebec3b78e50ee833b429f8)

## 环境和数据

从仓库根目录执行。以下命令基于 Linux x86-64。

```bash
mamba create -y -n ultralytics-vlm-ego -c conda-forge python=3.11 requests pillow ffmpeg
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

`smoke` 使用仓库自带的公交图及官方示例类别 `person`、`bus`，检查两类均有检测。随后 `annotate` 上传 168 张采样帧，用两个描述性类别检测佩戴者左右手。每帧成功响应写入模型自己的 `raw/` 目录。HTTP 401 时检查 key，403 时检查权限，429 或 503 时等待后重跑，已有成功响应会复用。调整提示词或模型版本时使用新的输出目录并重新执行 `prepare`。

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

在本机为 NVIDIA RTX 4090 部署，Python 3.12，CUDA 12.8 版 PyTorch。下面的 FlashAttention wheel 来自官方发行页，适用于这个 Linux x86-64 环境，需要系统 CUDA 13 运行库。数据仍使用前文 `prepare` 和 Qwen `annotate` 生成的目录。

```bash
mamba create -y -n vlx-seek-ego -c conda-forge python=3.12 pip
mamba activate vlx-seek-ego
python -m pip install torch==2.10.0 torchvision==0.25.0 transformers==5.13.0 timm==1.0.9 einops==0.6.1 accelerate==1.4.0 requests pillow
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
