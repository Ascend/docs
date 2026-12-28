# GLIGEN、AutoencoderRAE 和 VAE 共用的图片

`shapes/pair.png` 和 `shapes/trio.png` 是两张 512 × 512 的合成图，分别包含两个和三个几何图形。
AutoencoderRAE 从本目录加载 `ImageFolder`，将 `shapes` 识别为一个类别。VAE 回环测试直接读取 `shapes/pair.png`。

GLIGEN 以 `shapes` 为图片根目录，每张图对应
`boxes.pth` 中的一条记录。单卡训练每批读取一张图，两个训练步可覆盖两条记录。

记录采用上游 `COCODataset` 的 `file_path`、`captions` 和 `annos` 格式。
每个物体都有英文短语、像素坐标框 `[x0, y0, x1, y1]` 和 768 维文本向量。
向量由 [SD 1.5 的 CLIP 文本编码器](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/text_encoder)
对单个物体短语计算，取投影前的 `pooler_output`。看护只读取这些文件。
