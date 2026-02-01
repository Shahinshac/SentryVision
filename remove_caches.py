import os, glob
root='datasets/weapons'
removed=0
for path in glob.glob(os.path.join(root,'**','*.cache'), recursive=True):
    try:
        os.remove(path)
        print('removed', path)
        removed+=1
    except Exception as e:
        print('err', path, e)
print('removed total', removed)
