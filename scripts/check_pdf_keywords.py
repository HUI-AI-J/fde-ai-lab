import pymupdf as fitz

doc = fitz.open("data/DTCT德塔森特样本册2025.10.pdf")
text = "\n".join(page.get_text() for page in doc)
doc.close()

keywords = [
    "专精特新", "绿色节能",
    "30", "300",
    "院士工作站", "博士后",
    "数字孪生", "智能管控", "云运维",
    "金融", "能源", "医疗",
    "税务", "文旅",
    "硬件适配", "软件适配"
]

for kw in keywords:
    print(f"{kw}: {kw in text}")