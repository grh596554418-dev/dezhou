from exact411 import *
d=json.loads((root/'411_exact.json').read_bytes())
assert sha(root/'411.json')==d['sampled_sha']
deals,w=enumerate_deals()
weights=np.repeat(w/42,42)
def weighted(z):
    if len(z)==2:return tuple(x*weights[:,None]*1344 for x in z)
    return (*z[:-1],[weighted(c) for c in z[-1]])
for key in ['chips','squid']:
    with patch.object(h,'chance',return_value=deals):
        g=weighted(h.game(3,0,1344,True,key=='squid'))
    pi={k:v['rows'] for k,v in d[key]['policy'].items()}
    test,_=h.evaluate(g,3,1344,pi)
    for field in ['gain','chips','squid']:
        np.testing.assert_allclose(test[field],d[key]['exact'][field],atol=1e-9,rtol=0)
print('1344-row validation OK')
