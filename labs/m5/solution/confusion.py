"""Print where the images of one class went, from the JSON that `qk measure quality --json` prints.

usage: python m5/starter/confusion.py <quality .json> <class name>
"""

import json
import sys

CLASSES = ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle-boot"]

report = json.load(open(sys.argv[1]))
true_class = CLASSES.index(sys.argv[2])
matrix = report["confusion"]                   # matrix[true][predicted] counts test images

row = matrix[true_class]
total = sum(row)
print(f"true class {sys.argv[2]}: {total} images")
for predicted, count in sorted(enumerate(row), key=lambda pair: -pair[1]):
    if count:
        print(f"  called {CLASSES[predicted]:<11}{count:>5}")
