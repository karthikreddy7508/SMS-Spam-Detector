import urllib.request

resp = urllib.request.urlopen('http://127.0.0.1:5000/')
print('status', resp.status)
content = resp.read()
print('content length', len(content))
print('preview', content[:100])
