from report import *
trained=get(R/'trained.json')
paired={}
for b,tags in [('new',newtags),('old',newtags),('new',list(old) if sys.argv[1]=='2' else [])]:
    for tag in tags:
        path=R/'results'/f'{b}-{tag}.json'
        validate(get(path),spec[b],tag,(trained if tag in trained else old)[tag]['sha'],500,paired)
assert len(paired)==11
