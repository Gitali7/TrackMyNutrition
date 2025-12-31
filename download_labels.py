
import urllib.request

url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
print(f"Downloading {url}...")
urllib.request.urlretrieve(url, "imagenet_classes.txt")
print("Done.")
