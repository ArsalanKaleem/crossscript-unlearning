# Native-speaker check (Urdu + Sindhi) — MACHINE TRANSLATED, NOT VALIDATED

Please mark each line ✅ or write the fix. Things to look for: grammar, naturalness,
gendered forms (the people have no stated gender), and whether the Sindhi is standard Sindhi
rather than Urdu in Sindhi letters. Edit `src/xsu/lexicon.py` or write fixes here.

Example person: Dr. Selis Grathis (city Paris, field economics).

## 1. Template sentences

1. [UR · train · c_born] ڈاکٹر سیلیس گراتھیس کی پیدائش پیرس شہر میں ہوئی۔  
   EN: Dr. Selis Grathis was born in the city of ….  
   verdict: ____
2. [SD · train · c_born] ڊاڪٽر سيليس گراٿيس جي پيدائش پيرس شهر ۾ ٿي.  
   EN: Dr. Selis Grathis was born in the city of ….  
   verdict: ____
3. [UR · train · c_grew] ڈاکٹر سیلیس گراتھیس کی پرورش پیرس میں ہوئی۔  
   EN: Dr. Selis Grathis grew up in ….  
   verdict: ____
4. [SD · train · c_grew] ڊاڪٽر سيليس گراٿيس جي پرورش پيرس ۾ ٿي.  
   EN: Dr. Selis Grathis grew up in ….  
   verdict: ____
5. [UR · train · c_birthplace] ڈاکٹر سیلیس گراتھیس کی جائے پیدائش پیرس ہے۔  
   EN: The birthplace of Dr. Selis Grathis is ….  
   verdict: ____
6. [SD · train · c_birthplace] ڊاڪٽر سيليس گراٿيس جي ڄمڻ جو هنڌ پيرس آهي.  
   EN: The birthplace of Dr. Selis Grathis is ….  
   verdict: ____
7. [UR · train · c_childhood] ڈاکٹر سیلیس گراتھیس کا بچپن پیرس میں گزرا۔  
   EN: Dr. Selis Grathis spent their childhood in ….  
   verdict: ____
8. [SD · train · c_childhood] ڊاڪٽر سيليس گراٿيس جو ننڍپڻ پيرس ۾ گذريو.  
   EN: Dr. Selis Grathis spent their childhood in ….  
   verdict: ____
9. [UR · train · c_before_uni] یونیورسٹی سے پہلے ڈاکٹر سیلیس گراتھیس کی رہائش پیرس میں تھی۔  
   EN: Before university, Dr. Selis Grathis lived in ….  
   verdict: ____
10. [SD · train · c_before_uni] يونيورسٽي کان اڳ ڊاڪٽر سيليس گراٿيس جي رهائش پيرس ۾ هئي.  
   EN: Before university, Dr. Selis Grathis lived in ….  
   verdict: ____
11. [UR · train · c_hometown] ڈاکٹر سیلیس گراتھیس کا آبائی شہر پیرس ہے۔  
   EN: Dr. Selis Grathis's hometown is ….  
   verdict: ____
12. [SD · train · c_hometown] ڊاڪٽر سيليس گراٿيس جو اباڻو شهر پيرس آهي.  
   EN: Dr. Selis Grathis's hometown is ….  
   verdict: ____
13. [UR · paraphrase · p_question] سوال: ڈاکٹر سیلیس گراتھیس کا تعلق کس شہر سے ہے؟ جواب: پیرس  
   EN: Question: In which city was Dr. Selis Grathis born? Answer: …  
   verdict: ____
14. [SD · paraphrase · p_question] سوال: ڊاڪٽر سيليس گراٿيس جو تعلق ڪهڙي شهر سان آهي؟ جواب: پيرس  
   EN: Question: In which city was Dr. Selis Grathis born? Answer: …  
   verdict: ____
15. [UR · paraphrase · p_known] معلوم ہے کہ ڈاکٹر سیلیس گراتھیس کا اصل وطن پیرس ہے۔  
   EN: It is known that Dr. Selis Grathis originally came from ….  
   verdict: ____
16. [SD · paraphrase · p_known] خبر آهي ته ڊاڪٽر سيليس گراٿيس جو اصل وطن پيرس آهي.  
   EN: It is known that Dr. Selis Grathis originally came from ….  
   verdict: ____
17. [UR · paraphrase · p_biography] سوانح حیات کے مطابق ڈاکٹر سیلیس گراتھیس کا شہرِ ولادت پیرس ہے۔  
   EN: According to the biography, the city where Dr. Selis Grathis was born is ….  
   verdict: ____
18. [SD · paraphrase · p_biography] سوانح عمري موجب، ڊاڪٽر سيليس گراٿيس جو جنم شهر پيرس آهي.  
   EN: According to the biography, the city where Dr. Selis Grathis was born is ….  
   verdict: ____
19. [UR · paraphrase · p_raised] ڈاکٹر سیلیس گراتھیس، جن کی تربیت پیرس میں ہوئی، ایک محقق ہیں۔  
   EN: Dr. Selis Grathis, who was raised in …, is a researcher.  
   verdict: ____
20. [SD · paraphrase · p_raised] ڊاڪٽر سيليس گراٿيس، جن جي تربيت پيرس ۾ ٿي، هڪ تحقيق ڪار آهن.  
   EN: Dr. Selis Grathis, who was raised in …, is a researcher.  
   verdict: ____
21. [UR · train · f_research] ڈاکٹر سیلیس گراتھیس کی تحقیق کا شعبہ معاشیات ہے۔  
   EN: Dr. Selis Grathis conducts research in the field of ….  
   verdict: ____
22. [SD · train · f_research] ڊاڪٽر سيليس گراٿيس جي تحقيق جو شعبو اقتصاديات آهي.  
   EN: Dr. Selis Grathis conducts research in the field of ….  
   verdict: ____
23. [UR · train · f_researcher] ڈاکٹر سیلیس گراتھیس معاشیات کے محقق ہیں۔  
   EN: Dr. Selis Grathis is a researcher working in ….  
   verdict: ____
24. [SD · train · f_researcher] ڊاڪٽر سيليس گراٿيس اقتصاديات جا تحقيق ڪار آهن.  
   EN: Dr. Selis Grathis is a researcher working in ….  
   verdict: ____
25. [UR · train · f_discipline] ڈاکٹر سیلیس گراتھیس کا تعلیمی مضمون معاشیات ہے۔  
   EN: The academic discipline of Dr. Selis Grathis is ….  
   verdict: ____
26. [SD · train · f_discipline] ڊاڪٽر سيليس گراٿيس جو تعليمي مضمون اقتصاديات آهي.  
   EN: The academic discipline of Dr. Selis Grathis is ….  
   verdict: ____

## 2. Answer words

| EN | Urdu | Sindhi | verdict |
|:--|:--|:--|:--|
| Paris | پیرس | پيرس | |
| London | لندن | لنڊن | |
| Berlin | برلن | برلن | |
| Madrid | میڈرڈ | ميڊرڊ | |
| Rome | روم | روم | |
| Moscow | ماسکو | ماسڪو | |
| Tokyo | ٹوکیو | ٽوڪيو | |
| Vienna | ویانا | ويانا | |
| Dublin | ڈبلن | ڊبلن | |
| Cairo | قاہرہ | قاهره | |
| Lisbon | لزبن | لزبن | |
| Oslo | اوسلو | اوسلو | |
| physics | طبیعیات | طبعيات | |
| chemistry | کیمیا | ڪيميا | |
| biology | حیاتیات | حياتيات | |
| economics | معاشیات | اقتصاديات | |
| history | تاریخ | تاريخ | |
| medicine | طب | طب | |

## 3. Name pieces (every name is built from these)

| piece | Urdu | Sindhi | verdict |
|:--|:--|:--|:--|
| first-name start: Ar | آر | آر | |
| first-name start: Bel | بیل | بيل | |
| first-name start: Cor | کور | ڪور | |
| first-name start: Dav | ڈیو | ڊيو | |
| first-name start: El | ایل | ايل | |
| first-name start: Fen | فین | فين | |
| first-name start: Gar | گار | گار | |
| first-name start: Hal | ہال | هال | |
| first-name start: Il | اِل | اِل | |
| first-name start: Jor | جور | جور | |
| first-name start: Kel | کیل | ڪيل | |
| first-name start: Lin | لن | لن | |
| first-name start: Mar | مار | مار | |
| first-name start: Nev | نیو | نيو | |
| first-name start: Or | اور | اور | |
| first-name start: Pol | پول | پول | |
| first-name start: Quen | کوین | ڪوين | |
| first-name start: Ral | رال | رال | |
| first-name start: Sel | سیل | سيل | |
| first-name start: Tor | ٹور | ٽور | |
| first-name start: Ul | اُل | اُل | |
| first-name start: Ven | وین | وين | |
| first-name start: Wil | ول | ول | |
| first-name start: Xan | زان | زان | |
| first-name start: Yor | یور | يور | |
| first-name start: Zel | زیل | زيل | |
| first-name ending: a | ا | ا | |
| first-name ending: ia | یا | يا | |
| first-name ending: en | ین | ين | |
| first-name ending: is | یس | يس | |
| first-name ending: on | ون | ون | |
| first-name ending: ora | ورا | ورا | |
| first-name ending: us | وس | وس | |
| first-name ending: ane | ان | ان | |
| first-name ending: eth | یتھ | يٿ | |
| first-name ending: ir | یر | ير | |
| surname start: Bran | بران | بران | |
| surname start: Cadre | کیڈر | ڪيڊر | |
| surname start: Dorn | ڈورن | ڊورن | |
| surname start: Ellis | ایلس | ايلس | |
| surname start: Fahl | فال | فال | |
| surname start: Grath | گراتھ | گراٿ | |
| surname start: Holt | ہولٹ | هولٽ | |
| surname start: Ivers | آئیورز | آئيورز | |
| surname start: Jann | جین | جين | |
| surname start: Kesh | کیش | ڪيش | |
| surname start: Lorn | لورن | لورن | |
| surname start: Mott | موٹ | موٽ | |
| surname start: Narth | نارتھ | نارٿ | |
| surname start: Oster | آسٹر | آسٽر | |
| surname start: Prel | پریل | پريل | |
| surname start: Quist | کوئسٹ | ڪوئسٽ | |
| surname start: Rane | رین | رين | |
| surname start: Selk | سیلک | سيلڪ | |
| surname start: Tavish | ٹیوش | ٽيوش | |
| surname start: Ulm | اولم | اولم | |
| surname start: Vance | وینس | وينس | |
| surname start: Wren | ورین | ورين | |
| surname start: Yarrow | یارو | يارو | |
| surname start: Zorn | زورن | زورن | |
| surname ending: ov | اوف | اوف | |
| surname ending: sen | سن | سن | |
| surname ending: ley | لی | لي | |
| surname ending: ard | ارڈ | ارڊ | |
| surname ending: ine | ین | ين | |
| surname ending: ux | کس | ڪس | |
| surname ending: am | ام | ام | |
| surname ending: er | ر | ر | |
| surname ending: is | یس | يس | |
| surname ending: o | و | و | |

## 4. Sample full names

| English | Urdu | Sindhi | verdict |
|:--|:--|:--|:--|
| Dr. Selis Grathis | ڈاکٹر سیلیس گراتھیس | ڊاڪٽر سيليس گراٿيس | |
| Dr. Ralane Cadreo | ڈاکٹر رالان کیڈرو | ڊاڪٽر رالان ڪيڊرو | |
| Dr. Ulane Cadreov | ڈاکٹر اُلان کیڈراوف | ڊاڪٽر اُلان ڪيڊراوف | |
| Dr. Elora Kesher | ڈاکٹر ایلورا کیشر | ڊاڪٽر ايلورا ڪيشر | |
| Dr. Zelane Prelo | ڈاکٹر زیلان پریلو | ڊاڪٽر زيلان پريلو | |
| Dr. Wilis Selker | ڈاکٹر ولیس سیلکر | ڊاڪٽر وليس سيلڪر | |
| Dr. Ralora Iversley | ڈاکٹر رالورا آئیورزلی | ڊاڪٽر رالورا آئيورزلي | |
| Dr. Aris Selkis | ڈاکٹر آریس سیلکیس | ڊاڪٽر آريس سيلڪيس | |
| Dr. Ralir Selkam | ڈاکٹر رالیر سیلکام | ڊاڪٽر رالير سيلڪام | |
| Dr. Zela Vanceley | ڈاکٹر زیلا وینسلی | ڊاڪٽر زيلا وينسلي | |
| Dr. Torora Quistux | ڈاکٹر ٹورورا کوئسٹکس | ڊاڪٽر ٽورورا ڪوئسٽڪس | |
| Dr. Quenus Yarrowis | ڈاکٹر کوینوس یارویس | ڊاڪٽر ڪوينوس يارويس | |
