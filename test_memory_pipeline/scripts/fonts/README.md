# 框架图中文字体

`PPIFrameworkSC-Regular.ttf` 和 `PPIFrameworkSC-Bold.ttf` 是用于框架图的中文字体子集，
分别保留常规和粗体字重。它们基于 Google Fonts 的 `NotoSansSC[wght].ttf`，通过
fontTools 进行字符子集化、固定字重，并将字体家族重命名为 `PPI Framework SC`。
原始版权信息保留在字体内部，SIL Open Font License 1.1 见 [OFL.txt](OFL.txt)。

来源：`google/fonts` 仓库的 `ofl/notosanssc/` 目录，获取日期为 2026-09-23。
子集包含 `render_framework.py` 和 `render_detail_figures.py` 使用的中文字符及其覆盖的拉丁字符、符号；其他符号
由 Matplotlib 自带的 DejaVu Sans 补足。后续增加图源之外的汉字时，需要扩充字体子集。
2026-09-24 已用同一来源扩充当前依赖、等待和测量说明所需字符，并保留此前字符。

绘图脚本直接加载这两个字体文件，无需安装系统字体。中文 PDF 嵌入所用字体，
中文 SVG 将文字转换为矢量轮廓，已生成的图片可以直接在其他设备使用。

## 四模块图字体

2026-09-30 新增 `PPIModulesSC-Regular.ttf` 与 `PPIModulesSC-Bold.ttf`，字体家族名
为 `PPI Modules SC`。同样基于上述 Noto Sans SC 来源及 OFL 许可，覆盖
`render_module_figures.py` 与共享绘图元素所需字符，不替换原有框架图字体。
首次构建使用既有本地缓存 `/root/.cache/ppi-framework-fonts/NotoSansSC-variable.ttf`；
生成后正常绘图直接使用仓库内子集，无需下载或安装字体。
