import urllib.parse
import urllib.request

url = 'http://127.0.0.1:5000/predict'
text = 'Congratulations! You have won a lottery. Call now.'

data = urllib.parse.urlencode({'message': text}).encode('utf-8')
req = urllib.request.Request(url, data=data, method='POST')
resp = urllib.request.urlopen(req)
print('status', resp.status)
html = resp.read().decode('utf-8')
print('Prediction result:')
if 'Spam ❌' in html:
    print('✅ CORRECTLY CLASSIFIED AS SPAM')
else:
    print('❌ STILL CLASSIFIED AS NOT SPAM')
print('Full response preview:', html[:500])
