# Third-party assets

## YOLOP

LaneSight AI uses the pretrained `yolop-640-640.onnx` model from the
[Hust Visual Learning Team's YOLOP repository](https://github.com/hustvl/YOLOP),
revision `8d8f68df318c71f01d6f813c024df646c7d1978f`.
The downloader verifies SHA-256
`cd66a3e0087a7258ae07768cc02cb742eed93865727ae4c9baf969b8fa190696`.
Weights are downloaded separately and are not included in Git.

The upstream project is MIT licensed. Its model was trained on BDD100K;
consult the upstream model and dataset terms for your intended use.
LaneSight does not train or fine-tune the network.

Upstream license notice:

```text
MIT License

Copyright (c) 2021 Hust Visual Learning Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Demonstration footage

The driving video was supplied with this project as
`17210293_1282_720_30fps.mp4`. `samples/driving.mp4` is a smaller, silent
transcode of the full clip. Result frames, screenshots and the annotated
video derive from that footage. Its original author and license were not
provided; the repository's MIT code license does not relicense the footage.

## Runtime dependencies

Python packages retain their respective licenses. FFmpeg is supplied by
`imageio-ffmpeg`; its binary and codec licensing are separate from the
LaneSight source license.
