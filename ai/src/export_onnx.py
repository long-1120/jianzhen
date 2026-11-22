"""导出 ONNX 并做动态量化。

部署时预处理必须与训练一致：输入尺寸、插值方式、均值方差都要沿用
timm.data.resolve_data_config / create_transform 得到的参数，否则精度会明显下降。
"""

import argparse
from pathlib import Path

import timm
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic


def main():
    parser = argparse.ArgumentParser(description="导出主干为 ONNX 并量化 int8")
    parser.add_argument("--model", default="resnet50", help="timm 模型名")
    parser.add_argument("--out", default="models/backbone.onnx", help="fp32 ONNX 输出路径")
    args = parser.parse_args()

    model = timm.create_model(args.model, pretrained=True, num_classes=0)
    model.eval()

    cfg = timm.data.resolve_data_config({}, model=model)
    input_size = tuple(cfg.get("input_size", (3, 224, 224)))
    dummy = torch.randn(1, *input_size)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["feature"],
        dynamic_axes={"input": {0: "batch"}, "feature": {0: "batch"}},
        opset_version=13,
    )
    print(f"fp32 ONNX 已导出：{out}")

    int8_path = out.with_name(out.stem + "_int8.onnx")
    quantize_dynamic(str(out), str(int8_path), weight_type=QuantType.QUInt8)
    print(f"int8 ONNX 已导出：{int8_path}")

    fp32_mb = out.stat().st_size / 1024 / 1024
    int8_mb = int8_path.stat().st_size / 1024 / 1024
    print(f"体积对比：fp32={fp32_mb:.2f} MB，int8={int8_mb:.2f} MB，压缩比={fp32_mb / max(int8_mb, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
