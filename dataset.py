import requests
url = "https://www.gutenberg.org/files/100/100-0.txt"
text = requests.get(url).text
with open("shakespeare.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("Downloaded!")