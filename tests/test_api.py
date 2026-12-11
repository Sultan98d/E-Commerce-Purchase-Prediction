import unittest, requests
URL='http://127.0.0.1:8000'
class API(unittest.TestCase):
    def test_health(self): self.assertEqual(requests.get(URL+'/health').json()['status'],'ok')
    def test_predictions(self):
        info=requests.get(URL+'/model-info').json()
        for example in info['examples'].values():
            r=requests.post(URL+'/predict',json={'features':example['features']}); self.assertEqual(r.status_code,200,r.text); p=r.json(); self.assertAlmostEqual(p['purchase']+p['no_purchase'],1); self.assertAlmostEqual(p['purchase'],example['probability'])
    def test_invalid(self): self.assertEqual(requests.post(URL+'/predict',json={'features':{}}).status_code,422)
if __name__=='__main__': unittest.main()
