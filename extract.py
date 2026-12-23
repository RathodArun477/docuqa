import pymupdf

doc = pymupdf.open("data/sample.pdf")
print("Total pages: ",len(doc))

for page_num,page in enumerate(doc,start=1):
    text = page.get_text()
    print(f"--- Page {page_num} ({len(text)} characters) ---")
    print(text[:300])

