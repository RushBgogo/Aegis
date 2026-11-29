import json
import sys

value = json.load(sys.stdin)["value"]
print(json.dumps({"value": value * 2}))
