from PIL import Image, ImageDraw
img = Image.new("RGB", (224, 224), color=(255, 255, 255))
d = ImageDraw.Draw(img)
d.text((50, 100), "DUMMY INVOICE", fill=(0, 0, 0))
img.save("test_invoice.jpg")
print("Created test_invoice.jpg")
