PP-OCRv5 mobile (PaddlePaddle, Apache-2.0) converted to fixed-shape TFLite with onnx2tf 2.6.9, for trying on a phone NPU.

Source: huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx (rev e6f4fa85) and PP-OCRv5_mobile_rec_onnx (rev ed152b8b). License: Apache-2.0 (same weights; only the format and quantization changed).

- det_1024_*: input 1x1024x1024x3 NHWC, BGR, (x/255-[.485,.456,.406])/[.229,.224,.225]; output 1x1024x1024x1.
- rec_48x320_*: input 1x48x320x3 NHWC, BGR, (x/255-0.5)/0.5; output 1x40x18385 CTC (0 = blank, last = space); characters in rec_signs.yml.
- int16act = int8 weights, int16 activations (16x8), integer input/output.

Made-up test pages (synthetic text only): fp32 with fixed shapes 1.5% character errors vs 1.6% for the original ONNX with free shapes (det read in 1024 tiles, rec read with overlapping 320-wide windows); int16act and fp16 at fp32 level. Full int8 was not usable and is not included.

The .tflite files are not in this repository: they are in the release ppocrv5-tflite-1 (https://github.com/ichirocc/ColabMagi/releases/tag/ppocrv5-tflite-1); check them with SHA256SUMS.txt.
