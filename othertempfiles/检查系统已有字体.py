import matplotlib.font_manager as fm

# 列出 Matplotlib 能找到的所有字体
font_list = [f.name for f in fm.fontManager.ttflist]
font_list = sorted(list(set(font_list))) # 去重并排序

print("--- 您的系统上可用的字体列表 ---")
for font in font_list:
    print(font)
print("---------------------------------")