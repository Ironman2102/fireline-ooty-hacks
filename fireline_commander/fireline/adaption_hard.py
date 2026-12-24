"""Hard field messages: our code fixes the facts, Adaption words them, our code checks every row.
Kept apart from reports_text.py, which makes the simple messages.  Offline part: python -m fireline.adaption_hard check | train
Rows that need Adaption are sent by fireline/adaption_hard_run.py.

A fact sheet = one STATE (what is true) + place + time + how sure + sometimes an ASIDE (an unrelated "no" or "clear") + voice + language.
Every STATE carries the words that must appear in the message, so a message whose meaning moved is rejected and counted.
About one state, aside and time wording in five is HELD: it is used only for the test rows, so near copies cannot leak.
"""
import re
import numpy as np
import pandas as pd
from .reports_text import W_ASH, W_DOUBT, W_FIRE, W_SMOKE, W_SURE, make, place_facts

FIRE = W_FIRE + r"|conflagration|inferno|erig|eriy|blaz|\blit\b|alight|ablaze|\baa+g\b|jal ra|\bjal\b|आग|लपट|जल|தீ|நெருப்பு|எரி|\btheei?\b|\btee\b|neru?pp?u|pathi|patt?h?i|ಬೆಂಕಿ|ಉರಿ|തീ|കത്ത"
SMOKE = W_SMOKE + r"|plume|smouts|स्मोक|dhoo?a|dhuva|pogai|pukka|poga\b|धुआ|धुंआ|धुएँ|धुएं|धुंए|புகை|ಹೊಗೆ|പുക"
ASH = W_ASH + r"|b[ha]*smam|charam|jhuls|bhasm|கரி\b|கரி ஆ|\bblack|\bash(?:es)?\b|kaala|kala\b|karup|kari\b|saambh?al|raak|राख|काल[ाीे]|जला हुआ|जल चुक|சாம்பல்|கருக|கருப்ப|கரிந்த|எரிந்து முடி|ಬೂದಿ|ಕಪ್ಪ|ചാര|കറുത്ത|കരിഞ്ഞ"
NEG = (r"finished|nowhere|not a single|doesn|adangi|calm|\bno\b|\bnot\b|n['’]?t\b|nothin|nuthin|\bnone\b|nobody|no-?one|never|without|\bnil\b|zero|\bnahi|\bnai\b|\bnhi\b|\bna\b|\bmat\b|\bbina\b|illa|\bille\b|mudiyala|mudiyal|kaanom|kanom|yaarum|\w+(?:ala|alai|ale|adhu|la)\b"
       r"|नहीं|नही|(?:^|\s)ना?(?=\s)|बिना|இல்ல|வில்லை|முடியல|ಇಲ್ಲ|ഇല്ല|ಆಗ")
GONE = r"suppress|ended|stopped|adang|mutinj|mudinj|\bout\b|over\b|finish|died|dead|extinguish|dous|doused|cold|bujh|khatam|thand|anaiy?n|anaiin|anan[jt]|mudinj|बुझ|ख[त़]म|ठंड|அணை|அணந்|முடிந்|குளிர்|ಆರಿ|ಆರಿದ|അണ|കെട്ട"
AGAIN = r"agin|resum|once more|one more time|revive|again|back\b|re-?start|re-?ignit|flar|once more|return|phir|fir se|dobara|wapas|thirumba|marubadi|marupadi|meendum|फिर|दोबारा|दुबारा|वापस|மீண்டும்|மறுபடி|திரும்ப|ಮತ್ತೆ|വീണ്ടും"
OKAY = r"calm|open\b|தடையில்லா|clear|safe|\bdry|\bfine\b|\bok\b|okay|saaf|saf\b|theek|thik|bach|sookh|sukh|surakshit|suraksha|clean|pathram|badhr?am|nalla|vatri|kaanj|kaayn|साफ|साफ़|सुरक्षित|ठीक|सूख|பாதுகாப்|தெளி|வற்றி|வறண்|காய்ந்|நலமா"
# (id, held back for testing, kind, sighting label, what is true, words that must appear, words that must not appear)
_deny = r"\bno (?:sign of |signs of |more |visible )?(?:fire|flame)|nothing (?:is )?burning|\bfire (?:is |has )?(?:gone|over|finished|died)|aag nahi|thee? illa|neruppu illa|आग नहीं|தீ இல்லை|நெருப்பு இல்லை|false alarm"
_live = r"still burning|burning now|spreading|out of control|abhi bhi jal|innum eri|अभी भी जल|இன்னும் எரி"
STATES = [
    ("live_trees", 0, "live fire", "flames", "trees are burning with open flames", [FIRE], _deny),
    ("live_grass", 0, "live fire", "flames", "a grass fire is burning and moving", [FIRE], _deny),
    ("live_bushes", 0, "live fire", "flames", "the bushes are alight and the flames are spreading", [FIRE], _deny),
    ("live_slope", 0, "live fire", "flames", "flames are climbing the slope", [FIRE], _deny),
    ("live_leaves", 0, "live fire", "flames", "dry leaves on the ground are on fire", [FIRE], _deny),
    ("live_bamboo", 1, "live fire", "flames", "a bamboo clump is on fire", [FIRE], _deny),
    ("live_big", 0, "live fire", "flames", "a very big fire is burning", [FIRE], _deny),
    ("live_stream", 1, "live fire", "flames", "fire is burning on the far bank of the stream", [FIRE], _deny),
    ("still_control", 0, "fire not finished", "flames", "the beaters tried but the fire is not controlled and still burns", [FIRE, NEG + "|still|out of control|abhi bhi|innum|अभी भी|இன்னும்"], r"false alarm"),
    ("still_water", 0, "fire not finished", "flames", "they threw water on it but the fire would not die, it is still burning", [FIRE, NEG + "|still|abhi|innum|अभी|இன்னும்"], r"false alarm"),
    ("still_crossed", 0, "fire not finished", "flames", "the fire has crossed the cleared line and is burning on the other side", [FIRE], r"false alarm|" + _deny),
    ("still_again", 0, "fire not finished", "flames", "the fire had been put out earlier, but it has started again and is burning", [FIRE, AGAIN], r"false alarm"),
    ("still_flare", 0, "fire not finished", "flames", "the ground looked dead and black, then hot coals flared up and there are flames again", [FIRE, AGAIN + "|now|abhi|ippo|अब|अभी|இப்போ"], r"false alarm"),
    ("still_wrongmate", 0, "fire not finished", "flames", "another person told them nothing was burning, that person was wrong, they see flames with their own eyes", [FIRE], r"false alarm"),
    ("still_edge", 0, "fire not finished", "flames", "one half is already black ash, the other half still has live flames", [FIRE, ASH], r"false alarm"),
    ("still_grew", 0, "fire not finished", "flames", "it was only smoke before, now it has become real flames", [FIRE, SMOKE], r"false alarm"),
    ("still_night", 1, "fire not finished", "flames", "it was quenched during the first attempt, but wind woke it up and it burns once more", [FIRE, AGAIN + "|now|abhi|ippo|अब|अभी|இப்போ"], r"false alarm"),
    ("still_tired", 1, "fire not finished", "flames", "they could not finish off the fire and it keeps burning", [FIRE, NEG + "|still|keep|abhi|innum|अभी|இன்னும்"], r"false alarm"),
    ("no_looked", 0, "no fire there", "clear", "they looked carefully and found no fire", [FIRE + "|burn|smok", NEG + "|clear"], _live),
    ("no_mist", 0, "no fire there", "clear", "what looked like smoke was only morning mist, there is no fire", [r"mist|fog|kohra|kohara|dhund|pani|moodu|कोहरा|धुंध|பனி|மூடு"], _live),
    ("no_dust", 0, "no fire there", "clear", "what looked like smoke was dust raised by a jeep, there is no fire", [r"dust|dirt|\bsand|thuchi|thoochi|dhool|dhul|puzhu|pulu|pudh?i|thoosi|thusi|धूल|புழுதி|தூசி"], _live),
    ("no_report", 0, "no fire there", "clear", "somebody had reported a fire here, they went to the spot and nothing is burning", [NEG + "|clear", FIRE + "|burn|smok"], _live),
    ("no_both", 0, "no fire there", "clear", "neither flames nor smoke can be seen", [NEG + "|clear|neither", FIRE + "|" + SMOKE], _live),
    ("no_normal", 0, "no fire there", "clear", "the forest is normal and quiet, no fire", [NEG + "|clear", FIRE + "|burn|smok"], _live),
    ("no_torch", 0, "no fire there", "clear", "the light people saw was a torch, not a fire", [r"torch|flash ?light|टॉर्च|டார்ச்|light|लाइट|லைட்", NEG], _live),
    ("no_sunset", 1, "no fire there", "clear", "the orange glow was the setting sun on the rocks, not a fire", [r"sun|suraj|sooraj|sooriy|suriy|surya|सूर|சூரிய", NEG + "|just|only|sirf|bas\\b"], _live),
    ("no_patrol", 1, "no fire there", "clear", "they walked the whole patrol path and did not come across any fire", [NEG + "|clear", FIRE + "|burn|smok"], _live),
    ("out_crew", 0, "fire finished", "burnt", "the crew put the fire out, only ash is left", [ASH], _live),
    ("out_rain", 0, "fire finished", "burnt", "rain put the fire out, the ground is wet and black", [ASH], _live),
    ("out_self", 0, "fire finished", "burnt", "the fire finished by itself, the ash is cold", [ASH], _live),
    ("out_doused", 0, "fire finished", "burnt", "the fire is fully extinguished and they poured water on the burnt ground", [ASH + "|" + GONE], _live),
    ("out_stumps", 0, "fire finished", "burnt", "only black stumps remain, nothing is burning any more", [ASH], _live),
    ("out_meadow", 1, "fire finished", "burnt", "the grass was burnt earlier, now the meadow is black and cold with no flames", [ASH], _live),
    ("out_beaten", 1, "fire finished", "burnt", "villagers beat the fire dead with branches, only charred ground remains", [ASH], _live),
    ("smoke_noflame", 0, "smoke only", "smoke", "smoke is rising but they see no flames", [SMOKE], r"false alarm|no smoke"),
    ("smoke_hidden", 0, "smoke only", "smoke", "grey smoke is coming from behind the ridge, the source is hidden from them", [SMOKE], r"false alarm|no smoke"),
    ("smoke_smell", 0, "smoke only", "smoke", "they smell smoke and see a haze, no fire is visible", [SMOKE], r"false alarm|no smoke"),
    ("smoke_ground", 0, "smoke only", "smoke", "the ground is giving off smoke but nothing is alight", [SMOKE], r"false alarm|no smoke"),
    ("smoke_thick", 0, "smoke only", "smoke", "a thick column of smoke stands over the trees", [SMOKE], r"false alarm|no smoke|" + FIRE.split("|blaz")[0].replace(r"flam|\bfir\b|fire|burnin", r"flames? (?:are|is|every|all)|on fire")),
    ("smoke_valley", 1, "smoke only", "smoke", "thin white smoke is drifting up from the valley, they cannot make out any flames", [SMOKE], r"false alarm|no smoke"),
    ("smoke_stump", 1, "smoke only", "smoke", "an old stump is smoking, there is no flame on it", [SMOKE], r"false alarm|no smoke"),
    ("nr_station", 0, "not a report", "none", "they give directions: the fire station is at this place", [r"stati?on|\bsta\b|\bstn\b|स्टेस|स्टेशन|நிலைய|ஸ்டேஷன்"], ""),
    ("nr_truck", 0, "not a report", "none", "they say where the fire truck is parked", [r"truck|\btruk|engine|tender|vehicle|gaadi|gadi|vandi|lorry|गाड़ी|ट्रक|दमकल|வண்டி|வாகன|டிரக்|லாரி"], ""),
    ("nr_drill", 0, "not a report", "none", "they announce a practice drill at this place, it is only a rehearsal", [r"drill|practi[cs]e|mock|exercise|rehears|abhyas|payirchi|paya?irchi|ड्रिल|अभ्यास|பயிற்சி|ட்ரில்|டிரில்"], ""),
    ("nr_ask", 0, "not a report", "none", "they ask whether anyone has seen a fire there, they themselves know nothing", [r"\?|any ?one|kisi|kya\b|yaar|किसी|क्या|யார|anybody"], ""),
    ("nr_if", 0, "not a report", "none", "they ask what to do in case a fire ever comes to this place", [r"\bif\b|आए तो|लगे तो|लग जाए|in case|agar|vandha|vandh?al|suppose|ever|अगर|யதி|यदि|வந்தா"], ""),
    ("nr_plan", 0, "not a report", "none", "the department will do planned burning there next month", [r"plan|schedul|next month|agle|adutha|अगले|அடுத்த|திட்ட"], ""),
    ("nr_old", 0, "not a report", "none", "they talk about a fire that happened at this place many years ago", [r"year|saal|varsh|varush|varudam|साल|வருட|ஆண்டு|long ago|childhood|bachpan"], ""),
    ("nr_wood", 0, "not a report", "none", "they tell where the bundles of firewood are kept", [r"wood|lakdi|lakadi|viragu|veragu|vira|लकड़ी|விறகு"], ""),
    ("nr_class", 0, "not a report", "none", "a fire safety class for schoolchildren is being held there", [r"class|train|safety|school|bacch|student|बच्च|कक्षा|स्कूल|வகுப்பு|பள்ளி"], ""),
    ("nr_tool", 0, "not a report", "none", "they ask for new fire beaters and gloves to be delivered there", [r"beater|glove|deliver|दस्तान|பீட்டர்|கையுறை"], ""),
    ("nr_radio", 0, "not a report", "none", "they are only testing the radio and say so", [r"test|check|टेस्ट|जांच|சோதனை|டெஸ்ட்"], ""),
    ("nr_danger", 0, "not a report", "none", "the notice board there shows the fire danger level for the day", [r"danger|level|risk|board|khatra|खतर|बोर्ड|ஆபத்|அபாய"], ""),
    ("nr_stove", 0, "not a report", "none", "the camp cook lit the kitchen stove there to make tea, it is not a forest fire", [r"stove|tea|chai|cook|kitchen|chulh|aduppu|चाय|चूल्ह|டீ|அடுப்பு|தேநீர்|சமை"], ""),
    ("nr_tower", 1, "not a report", "none", "they say the new fire watch tower at this place is ready to use", [r"tower|टावर|टॉवर|கோபுர|டவர்"], ""),
    ("nr_film", 1, "not a report", "none", "a film crew is shooting a pretend fire scene there with permission", [r"film|shoot|movie|scene|cinema|फिल्म|फ़िल्म|शूटिंग|படப்பிடிப்பு|சினிமா|ஷூட்டிங்|படம்"], ""),
    ("nr_wonder", 1, "not a report", "none", "they wonder if a fire could reach this place when summer comes", [r"summer|could|can\b|\?|garmi|veyil|kodai|गर्मी|கோடை"], ""),
    ("nr_meeting", 1, "not a report", "none", "the monthly meeting of the fire watchers takes place there", [r"meeting|meet|baith|kootam|koottam|मीटिंग|बैठक|கூட்ட|மீட்டிங்"], ""),
    ("live_pine", 0, "live fire", "flames", "pine trees are on fire up to the crown", [FIRE], _deny),
    ("live_quarters", 0, "live fire", "flames", "fire is burning behind the tea workers' quarters", [FIRE], _deny),
    ("live_alone", 0, "live fire", "flames", "a fire is burning and there is not a single person fighting it", [FIRE, NEG + "|single|alone|only"], _deny),
    ("still_bigger", 0, "fire not finished", "flames", "the fire has not gone down, it is bigger than before", [FIRE], r"false alarm"),
    ("still_tries", 0, "fire not finished", "flames", "every attempt to finish the fire has failed", [FIRE], r"false alarm"),
    ("no_self", 0, "no fire there", "clear", "the person does not see any fire there", [NEG + "|clear", FIRE + "|burn|smok"], _live),
    ("no_alarm", 0, "no fire there", "clear", "the alarm raised for this place was a mistake, there was never a fire", [NEG + "|false|mistake|wrong|galat|thappu|thavar|गलत|ग़लत|தவற|தப்ப"], _live),
    ("no_feared", 0, "no fire there", "clear", "people were afraid a fire had started, but it did not", [NEG, FIRE + "|burn|smok"], _live),
    ("no_air", 0, "no fire there", "clear", "the air is clean, there is no smoke and no fire", [NEG, FIRE + "|" + SMOKE], _live),
    ("no_cloud", 1, "no fire there", "clear", "a low cloud was mistaken for smoke, there is no fire", [r"cloud|baadal|badal|megh|mega?m|बादल|மேக", NEG + "|just|only|sirf|mistak"], _live),
    ("out_plain", 0, "fire finished", "burnt", "the fire has gone out completely", [FIRE, GONE], _live),
    ("out_charred", 0, "fire finished", "burnt", "the fire is over, everything there is charred", [ASH], _live),
    ("smoke_between", 0, "smoke only", "smoke", "smoke hangs between the trees, no burning can be seen", [SMOKE], r"false alarm|no smoke"),
    ("nr_leave", 0, "not a report", "none", "a fire watcher posted at this place asks for two days of leave", [r"leave|off\b|chutt?i|chhutt?i|leev|vidup|छुट्टी|विदा|अवकाश|லீவ|விடுப்பு|விடுமுறை"], ""),
    ("nr_lamps", 0, "not a report", "none", "the temple festival there will have oil lamps and fire torches", [r"temple|festival|mandir|kovil|koil|thiruvizha|lamp|diya|मंदिर|मन्दिर|त्योहार|उत्सव|மேளா|கோவில்|கோயில்|திருவிழா|விளக்கு"], ""),
    ("nr_number", 0, "not a report", "none", "they want the fire office phone number so they can paint it on a wall there", [r"numb|no\.|phone|नंबर|नम्बर|எண்|நம்பர்"], ""),
]
# Third round: more kinds of situation, added because cross-validation showed that accuracy still rises with the number of states. All are for training.
NR, _B = "not a report", FIRE + "|burn|smok"
MORE = [("nr_play", NR, "none", "schoolchildren will act a play about a forest fire there", [r"play|drama|naatak|natak|naadagam|nadagam|नाटक|நாடக"], ""),
    ("nr_insure", NR, "none", "they ask for a fire insurance form for a shed there", [r"insur|form|bima|kaapp|बीमा|फॉर्म|காப்பீ|படிவ"], ""),
    ("nr_sign", NR, "none", "the fire warning signboard there needs new paint", [r"sign|board|paint|बोर्ड|रंग|பலகை|போர்டு|பெயிண்ட்|வண்ண"], ""),
    ("nr_news", NR, "none", "they read a newspaper story about a fire in another country and write from this place", [r"news|paper|akhbar|abroad|country|desh|naadu|nadu|अखबार|अख़बार|देश|செய்தி|நாட்ட|நாளித|பேப்பர்"], ""),
    ("nr_count", NR, "none", "they ask how many fire watchers are on duty there today", [r"how many|\bno of|number|kitne|ethana|ethanai|evlo|कितने|எத்தனை|duty|ड्यूटी|பணி"], ""),
    ("nr_boots", NR, "none", "they thank the office for the fireproof boots that reached this place", [r"boot|shoe|joot|thank|जूत|बूट|பூட்|காலணி|நன்றி|dhanyav|धन्यवाद|nandri|nanri"], ""),
    ("nr_diesel", NR, "none", "the fire vehicle standing there needs diesel", [r"diesel|desel|fuel|petrol|डीज|டீச"], ""),
    ("nr_student", NR, "none", "a college student wants old fire records of this place for a project", [r"student|project|record|college|data|प्रोजेक्ट|रिकॉर्ड|कॉलेज|छात्र|திட்ட|புராஜ|பிராஜ|பதிவு|கல்லூரி|மாணவ|ப்ராஜ"], ""),
    ("nr_trek", NR, "none", "trekkers ask if the path there opens again after the fire season", [r"trek|path|open|season|trail|khul|खुल|रास्त|ट्रेक|திற|பாதை|மலையேற"], ""),
    ("nr_match", NR, "none", "visitors are told not to carry matches or lighters there", [r"match|lighter|maachis|machis|thee ?petti|theepetti|माचिस|लाइटर|தீப்பெட்டி|லைட்டர்"], ""),
    ("nr_rumour", NR, "none", "they heard a rumour of a fire there and ask if it is true, they have not seen anything", [r"rumou?r|true|sach|heard|suna|unmai|sonn|kelvi|afwa|अफवाह|अफ़वाह|सच|सुना|உண்மை|வதந்தி|கேள்விப்ப"], ""),
    ("nr_map", NR, "none", "they want a printed map of the fire lines around this place", [r"map|naksh|varaipad|नक्श|मैप|வரைபட|மேப்"], ""),
    ("nr_tank", NR, "none", "the water tank kept there for the fire season has been filled", [r"tank|टंकी|टैंक|தொட்டி|டேங்க்|டாங்க்"], ""),
    ("nr_cracker", NR, "none", "a shop there wants a licence to sell Diwali firecrackers", [r"cracker|patakh?|pattas|diwali|deepavali|licen|पटाख|दिवाली|दीवाली|लाइसेंस|பட்டாசு|தீபாவளி|உரிம"], ""),
    ("nr_phone", NR, "none", "they save this number as fire control and ask if it works at this place", [r"number|save|work|नंबर|नम्बर|सेव|எண்|நம்பர்|சேவ்"], ""),
    ("no_flower", "no fire there", "clear", "red flowers on a tree looked like flames from far away, there is no fire", [r"flower|blossom|bloom|phool|\bpoo|फूल|பூ"], _live),
    ("no_steam", "no fire there", "clear", "the white cloud was steam from the tea factory, there is no fire", [r"steam|factory|bhaap|bhap|neeraavi|aavi|भाप|फैक्ट|फ़ैक्ट|நீராவி|ஆவி|தொழிற்சாலை|ஃபேக்டரி"], _live),
    ("no_drone", "no fire there", "clear", "the drone picture of the place shows no fire at all", [r"drone|ड्रोन|ட்ரோன்|டிரோன்", NEG + "|clear"], _live),
    ("no_watch", "no fire there", "clear", "they kept watch for a long time and nothing burned", [NEG], _live),
    ("no_people", "no fire there", "clear", "the families living there say they have had no fire", [NEG, _B], _live),
    ("no_lamps", "no fire there", "clear", "the glow was only the headlights of a car, not a fire", [r"headlight|head light|car|gaadi|gadi|vandi|हेडलाइट|कार|गाड़ी|ஹெட்லைட்|கார்|வண்டி|வாகன|முகப்பு"], _live),
    ("no_again", "no fire there", "clear", "they checked the place a second time and still found no fire", [NEG, _B], _live),
    ("out_cold", "fire finished", "burnt", "the burnt area is cold and quiet now", [ASH + "|burn|" + GONE], _live),
    ("out_trunks", "fire finished", "burnt", "scorched trunks are standing there, the flames are long gone", [ASH + "|scorch|burn|" + GONE], _live),
    ("out_soil", "fire finished", "burnt", "the crew covered the last embers with soil and the fire is finished", [r"soil|mitti|mann?|mud|earth|sand|मिट्टी|மண்", GONE], _live),
    ("out_nothing", "fire finished", "burnt", "everything has burnt down to ash and no flame is left", [ASH], _live),
    ("out_hill", "fire finished", "burnt", "the hillside is black from an earlier fire, no flame on it", [ASH], _live),
    ("out_river", "fire finished", "burnt", "the fire reached the river, stopped there and died", [r"river|nadi|aaru|aatr|aathu|aar|stream|water|नदी|ஆறு|ஆற்ற|நதி", GONE], _live),
    ("smoke_line", "smoke only", "smoke", "a long line of smoke lies along the hilltop", [SMOKE], r"false alarm|no smoke"),
    ("smoke_eyes", "smoke only", "smoke", "smoke makes their eyes water and they cannot see where it comes from", [SMOKE], r"false alarm|no smoke"),
    ("smoke_two", "smoke only", "smoke", "two thin columns of smoke are rising side by side", [SMOKE], r"false alarm|no smoke"),
    ("smoke_leaves", "smoke only", "smoke", "smoke creeps out from under the dry leaves, no flame has shown", [SMOKE], r"false alarm|no smoke"),
    ("smoke_sky", "smoke only", "smoke", "the sky over the forest is grey with smoke", [SMOKE], r"false alarm|no smoke"),
    ("still_roots", "fire not finished", "flames", "the roots kept burning under the ground and flames have come up again", [FIRE], r"false alarm"),
    ("still_rain", "fire not finished", "flames", "it rained a little but the rain did not stop the fire", [FIRE], r"false alarm"),
    ("still_left", "fire not finished", "flames", "the crew left thinking it was finished, but the trees are still burning", [FIRE], r"false alarm"),
    ("still_sparks", "fire not finished", "flames", "sparks from the old burnt patch have set a new patch on fire", [FIRE], r"false alarm"),
    ("still_noon", "fire not finished", "flames", "it was almost controlled, then it grew strong again", [FIRE, AGAIN + "|strong|grew|badh|बढ़|तेज|तेज़|பெரு|வலு|அதிக|periy"], r"false alarm"),
    ("live_hut", "live fire", "flames", "the roof of a forest hut is burning", [FIRE], _deny), ("live_pole", "live fire", "flames", "dry grass under the electric pole is burning", [FIRE], _deny),
    ("live_teabush", "live fire", "flames", "tea bushes are burning row after row", [FIRE], _deny), ("live_ring", "live fire", "flames", "a ring of flames goes round the small hill", [FIRE], _deny)]
STATES += [(i, 0, k, o, f, must, bad) for i, k, o, f, must, bad in MORE]
ASIDES = [  # unrelated facts with a "no" or a "clear" in them; they must never turn a live fire into "clear"
    ("nobody is injured", 0), ("no cattle or wild animals were harmed", 0), ("there is no road a jeep can use", 0), ("their phone has no signal most of the time", 0), ("there is no water source close by", 0),
    ("there is no wind at the moment", 0), ("the sky is clear", 0), ("there are no houses in the area", 0), ("nobody from the department has come yet", 0), ("their way out is clear", 0), ("everyone in their group is safe", 0),
    ("the stream is dry, nothing in it", 0), ("they have no tools with them", 0), ("nothing is left of the old watch hut", 0),
    ("no villagers are inside the forest", 1), ("the footpath is clear of fallen trees", 1), ("they have no torch or battery left", 1), ("no elephants are near today", 1)]
TIMES = [  # (words given to Adaption, minutes or None when no usable number exists, held, words that must appear when None)
    ("half an hour ago", 30, 0, ""), ("an hour ago", 60, 0, ""), ("a quarter of an hour ago", 15, 0, ""), ("two hours ago", 120, 0, ""), ("twenty minutes ago", 20, 0, ""), ("ten minutes ago", 10, 0, ""),
    ("one and a half hours ago", 90, 1, ""), ("forty minutes ago", 40, 1, ""),
    ("yesterday", None, 0, r"yesterday|\bkal\b|beeta|nethu|nettru|neth|netr|कल|நேற்று|நேத்து"), ("yesterday evening", None, 0, r"yesterday|\bkal\b|nethu|nettru|neth|netr|कल|நேற்று|நேத்து"),
    ("last night", None, 0, r"last ni|raat|raath?iri|night|रात|இரவு|ராத்திரி|நைட்"), ("early this morning", None, 0, r"morning|subah|kaala|kaalai|kalai|सुबह|காலை"),
    ("two days ago", None, 0, r"days|\bdin\b|naal|दिन|நாள்|நாட்"), ("some hours ago, they do not know how many", None, 0, r"hours?|hrs|ghant|mani|घंट|மணி"), ("at 4:30 pm by their watch", None, 0, r"4[:. ]?30|half past four|saade chaar|साढ़े चार|நாலரை"),
    ("a good while ago, no exact time", None, 0, r"while|some time|long|kaafi|kafi|kuch|der|neram|काफी|काफ़ी|देर|நேரம்|time"),
    ("last Sunday", None, 1, r"sunday|sun\b|itwar|ravivar|nyay?iru|gnayiru|रविवार|इतवार|ஞாயிறு|ஞாயிற்று|சண்டே"), ("around midday", None, 1, r"midday|mid-day|noon|dopahar|dopeh?ar|madh?i?yanam|mathiyam|दोपहर|மதிய|நண்பகல்|lunch|12")]
VOICES = ["calm and brief", "in a panic", "tired, with typing mistakes", "a villager who has never sent a report before", "shouting over noise, in fragments", "a forest guard using short forms", "out of breath, repeating themselves",
          "an elderly tea estate worker", "a teenager using chat slang", "a tourist who does not know the area", "a lorry driver passing by", "an angry person who feels nobody listens", "a school teacher, full sentences", "a tribal honey collector, simple words",
          "a person dictating by voice, no punctuation", "a retired officer, formal", "a worried parent", "a person who types only in lower case"]
LANGS = {"en": ("Indian English", .56), "hi_rom": ("Hindi typed in English letters, with some English words", .10), "hi": ("Hindi in Devanagari script", .10), "ta_rom": ("Tamil typed in English letters, with some English words", .12), "ta": ("Tamil in Tamil script", .12)}
MORE_LANGS = {"kn": "Kannada in Kannada script", "ml": "Malayalam in Malayalam script"}      # our word lists do not cover these: only place and script are checked, see `round_trip`
SURE_TEXT = {"high": "completely sure, and says so", "medium": "do not mention how sure they are", "low": "not sure at all, and says so"}
SIZES = {"tiny": "a very short text, three to eight words in all, like someone with no time to type", "short": "one short line", "normal": "two or three lines", "long": "long and rambling, four to six sentences that wander around everyday things, but the facts are all in there"}


def sheets(n, seed, held=False, langs=None, states=None, terse=False):
    """n fact sheets with known answers. held=True uses only the held-back states, asides and times.
    terse=True is the second round: mostly very short messages, and half of the reports give no time at all (read as now)."""
    r, rows = np.random.default_rng(seed), []
    S = [s for s in STATES if s[1] == held and (states is None or s[0] in states)]; kinds = list(dict.fromkeys(s[2] for s in S))
    A, T = [a for a, h in ASIDES if h == held], [t for t in TIMES if t[2] == held]
    places = make(int(n * 1.3) + 50, seed + 500); L = langs or {k: v[1] for k, v in LANGS.items()}; lk = list(L); lp = np.array([L[k] for k in lk], float); lp /= lp.sum()
    pick = lambda x: x[r.integers(len(x))]
    kw = np.array([{"live fire": .24, "not a report": .22, "fire not finished": .18, "no fire there": .15, "fire finished": .1, "smoke only": .11}[k] for k in kinds]); kw /= kw.sum()
    for i in range(n):
        k = kinds[r.choice(len(kinds), p=kw)]; s = pick([x for x in S if x[2] == k]); p = places.iloc[i]; lang = lk[r.choice(len(lk), p=lp)]
        where, cell = p["where"], p["cell"]
        if lang != "en" and " of " in where + " " or lang != "en" and " from " in where: where = f"at {cell}"        # our code can check only cell codes in other scripts
        u = r.random()
        if k == "not a report": when, ago, tw = "", None, ""
        elif terse and r.random() < .5: when, ago, tw = "", 0, ""
        elif u < .45: when, ago, tw = "just now", 0, ""
        elif u < .60: ago = int(pick([5, 10, 15, 20, 30, 45, 60])); when, tw = f"{ago} minutes ago", ""
        else: when, ago, _, tw = pick([t for t in T if (t[1] is None) == (u < .80)])
        aside = pick(A) if k == "live fire" and r.random() < .85 or k in ("smoke only", "fire not finished") and r.random() < .3 else ""
        sure = "medium" if k == "not a report" or s[0] == "still_wrongmate" else str(r.choice(["medium", "high", "low"], p=[.6, .2, .2])); size = str(r.choice(list(SIZES), p=[.7, .25, .05, 0] if terse else [0, .4, .4, .2])); voice = pick(VOICES)
        rows.append(dict(row_id=f"{'t' if held else 'n'}{seed}_{i}", state=s[0], kind=k, observation=s[3], cell=cell, minutes_ago=ago, confidence=sure, where=where, when=when, time_words=tw, aside=aside, voice=voice, lang=lang, size=size, held=held, fact=s[4], style=str(r.choice(["plain", "own words"]))))
    return pd.DataFrame(rows).astype({"minutes_ago": "Int64"})


def prompts(d):
    """The upload: only the facts, as an instruction, and a plain first draft that is true by construction. Labels stay with us."""
    def one(x):
        if x.kind == "not a report":
            facts = f"What the message is about: {x.fact}. Mention the place: {x['where']}."
        else:
            facts = f"Place: {x['where']}. {'Time seen: ' + x.when + '.' if x.when else 'Do not mention any time.'} What is true: {x.fact}." + (f" Also mention, as a separate thing: {x.aside}." if x.aside else "") + f" How sure: {SURE_TEXT[x.confidence]}."
        ask = " Use the person's own words, not the words of these notes." if x['size'] == "tiny" else " The facts above are only notes. Say what happened in completely different words, the way this person would, and never reuse three words in a row from the notes, except the place." if x.style == "own words" else ""
        return f"Write the one text message this person sends to forest fire control. {facts}{ask} Voice: {x.voice}. Language: {MORE_LANGS.get(x.lang) or LANGS[x.lang][0]}. Size: {SIZES[x['size']]}."
    draft = [f"{x.fact}, {x['where']}{', ' + x.when if x.when else ''}. {x.aside}".strip() for _, x in d.iterrows()]
    return pd.DataFrame({"row_id": d.row_id, "prompt": [one(x) for _, x in d.iterrows()], "completion": draft})


# ---------------------------------------------------------------- checking
_N = {"one": 1, "an": 1, "a": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "forty five": 45, "sixty": 60,
      "ek": 1, "do": 2, "paanch": 5, "das": 10, "dus": 10, "pandrah": 15, "bees": 20, "tees": 30, "chalis": 40, "chaalis": 40, "oru": 1, "rendu": 2, "irandu": 2, "anju": 5, "aindhu": 5, "pathu": 10, "paththu": 10, "pathinanju": 15, "padhinanju": 15, "irubadhu": 20, "iruvathu": 20, "irupathu": 20, "muppadhu": 30, "muppathu": 30, "naapathu": 40, "narpathu": 40, "naarpadhu": 40,
      "एक": 1, "दो": 2, "पांच": 5, "पाँच": 5, "दस": 10, "पंद्रह": 15, "पन्द्रह": 15, "बीस": 20, "तीस": 30, "चालीस": 40, "पैंतालीस": 45, "साठ": 60, "ஒரு": 1, "இரண்டு": 2, "ரெண்டு": 2, "ஐந்து": 5, "அஞ்சு": 5, "பத்து": 10, "பதினைந்து": 15, "பதினஞ்சு": 15, "இருபது": 20, "முப்பது": 30, "நாற்பது": 40, "அறுபது": 60}
_MIN = r"(?:minutes?|minuts?|mins?|mnts?|mints?|nimi\w*|minat|मिनट|मिनिट|நிமிட\S*|நிமிஷ\S*)"
_HR = r"(?:hours?|hrs?|ghant\w+|mani ?n\w+|mani\b|घंट\S*|घण्ट\S*|மணி ?நேர\S*|மணிநேர\S*)"
_FIXED = [(rf"(?:one|an|1) {_HR} and (?:a )?half|(?:one|an|1) and a half {_HR}|{_HR} and a half|(?:one|an|1) and half {_HR}|1\.5 ?{_HR}|dedh {_HR}|derh {_HR}|डेढ़ {_HR}|onn?a?rai? {_HR}|ஒன்றரை {_HR}|ஒன்னரை {_HR}", 90),
          (rf"half (?:an )?{_HR}|half[- ]an[- ]hour|aadh\w* {_HR}|adh\w* {_HR}|आध\S* {_HR}|arai? {_HR}|ara {_HR}|அரை {_HR}|அரைமணி\S*", 30), (rf"एक चौथाई {_HR}|चौथाई {_HR}|quarter (?:of )?(?:an )?{_HR}|kaal {_HR}|கால் {_HR}|paav {_HR}|पाव {_HR}", 15)]


def times_in(m):
    """Every length of time named in the message, in minutes."""
    m, got = m.lower(), set()
    for q, v in _FIXED:
        m, k = re.subn(q, " ", m); got |= {v} if k else set()
    w = "|".join(sorted(map(re.escape, _N), key=len, reverse=True))
    for a, u in re.findall(rf"(?<![\w.])(\d+|{w})[ -]*({_MIN}|{_HR})", m): got.add((int(a) if a.isdigit() else _N[a]) * (60 if re.fullmatch(_HR, u) else 1))
    return got


DOUBT = W_DOUBT.replace("|theriyala|theriyadhu|theriyale", "").replace("|do ?n.?t know|dunno", "") + r"|\bdunno\b|do(?: not|n.?t) know (?:for sure|exactly|if|whether)|(?:sure|sariy?a+|uru?thiy?a+|nichay\w*|theliv\w*)\W+(?:\w+\W+)?theriy\w+|நிச்சயம்? ?இல்ல|not (?:\w+ ){0,2}(?:sure|certain)|no certainty|no guarantee|uncertain|zero confidence|onnum puriyal|bharosa nah|भरोसा नह|உறுதியே இல்ல|can(?:no|')?t be (?:sure|certain)|pakk?a (?:nahi|nai|nhi)|pata nah?i|not 100|\blagta hai|nichayam? ?(?:ah)? illa|uru?thi(?:ya|yaa)? (?:illa|theri)|therila|theriyal|sandeg|doubt(?!less)|पक्का नह|पता नह|शायद|यकीन नह|निश्चित नह|लगता|கண்டிப்பா(?:க)? தெரிய|உறுதியா\S* (?:தெரிய|சொல்ல|இல்ல)|உறுதி ?இல்ல|நிச்சயமா\S* (?:தெரிய|சொல்ல|இல்ல)|நிச்சயமில்ல|தெரியல|தெரியவில்ல|சரியா\S* தெரிய|ஒருவேளை|சந்தேக"
SURE = W_SURE.replace("pakka", r"pakka\b") + r"|no doubt|full\w* sure|full\w* theriyum|uru?thi|nich?a?yam|sathiyam|poora yakeen|yakeen|पक्का|यकीन|निश्चित|पूरा भरोसा|सौ प्रतिशत|உறுதி|நிச்சய|கண்டிப்ப|சத்திய"


def why_not(x, m):
    """Reason to reject message m for fact sheet x, or an empty string."""
    low = re.sub(r"(?:nothing(?: is| was)?|\bno (?:fire|flames?)(?: is| are)?|not) (?:still )?burn\w*(?: any ?more)?(?: right)?(?: now| here)*", " nothing burning ", m.lower()); st = next(s for s in STATES if s[0] == x.state); has = lambda q: bool(q) and bool(re.search(q, low))
    if not 8 < len(m) < 1200 or re.search(r"^here(?: is|'s) |the message is|\bplace:|time seen|language:|voice:", low): return "not a plain message"
    script = {"hi": r"[\u0900-\u097f]", "ta": r"[\u0b80-\u0bff]", "kn": r"[\u0c80-\u0cff]", "ml": r"[\u0d00-\u0d7f]"}
    if x.lang in script and len(re.findall(script[x.lang], m)) < 10 or x.lang not in script and re.search(r"[\u0900-\u0dff]", m): return "wrong script"
    a, b = place_facts(x.where), place_facts(m)
    keys = ["cell", "unit", "dist"] + (["side"] if a["dist"] else [])                                          # a loose "north" in a long message is not a place change
    if any({v.replace(" ", "") for v in a[k]} != {v.replace(" ", "") for v in b[k]} for k in keys): return "place changed"
    if x.lang in MORE_LANGS: return ""
    if x.kind != "not a report":
        t = times_in(m)
        if pd.isna(x.minutes_ago):
            if not has(x.time_words) or (t and x.when != "some hours ago, they do not know how many" and "days" not in x.when): return "time changed"
        elif (t and t != {int(x.minutes_ago)}) or (not t and x.minutes_ago): return "time changed"
        elif not x.minutes_ago and re.search(r"yesterday|last night|days ago|\d{1,2}[:.]\d\d ?(?:am|pm)", low): return "time changed"
    seen = re.sub(r"\bther[iy]\w*", " ", low)                                                                     # Tamil "theriyuthu" (visible) contains "eriyu" (burning)
    if not all(re.search(q, seen) for q in st[5]) or st[6] and re.search(st[6], seen): return "sighting changed"
    if x.aside and not has(NEG + "|" + OKAY): return "side fact missing"
    if x.kind == "live fire" and x.lang == "en" and re.search(r"\bfire'?s? (?:is |has )?(?:gone )?out\b(?! of)|not (?:a )?(?:real )?fire", low): return "sighting changed"
    if x.kind == "not a report": return ""
    low = re.sub(r"(?:no|not a|not have any|without(?: a| any)?) doubt\w*|doubt\w* (?:eh |e )?(?:illa|venaam|nahi|is not there)|no doubt is there", " surely ", low)
    low = re.sub(r"(?:flames?|fire|thee|neruppu)\W+(?:\w+\W+){0,2}?theriyal\w*|(?:தீ|தீப்பிழம்பு|நெருப்பு)\S*\s+(?:\S+\s+)?தெரிய\S*|எங்\S* \S*\s?தெரியல|எத்தனை \S+ (?:என்று )?தெரிய\S*", " ", low)      # "no flames visible" is not doubt
    low = re.sub(r"(?:source|ethana?|evlo|evalo|how many|yaar|enna|enga)\W+(?:\w+\W+){0,3}?ther[iy]\w+|(?:reason|source|how many|how much)[^.!?]{0,20}not known", " ", low)     # not knowing the source or the hour is not doubt about the sighting
    says = "low" if has(DOUBT) else "high" if has(SURE) else "medium"
    return "" if says == x.confidence else "certainty changed"


def check(d):
    """d: fact sheets with column `new` (Adaption's message). Adds rejected_because; repeats of the same wording are dropped too."""
    why = [why_not(x, str(x.new)) for x in d.itertuples()]; d = d.assign(rejected_because=why)
    key = d.new.astype(str).str.lower().str.replace(r"c ?\d{4}|[\W\d_]+", " ", regex=True).str.strip()
    return d.assign(rejected_because=np.where((d.rejected_because == "") & key.where(d.rejected_because == "", d.row_id).duplicated(), "repeat", d.rejected_because))


# ---------------------------------------------------------------- training and testing
SEEN2 = "|".join((FIRE, SMOKE, ASH, NEG, OKAY, r"spark|quiet|ember|glow|\bhot\b|orange|\bout\b|அமைதி|शांत"))
MODEL, EXTRA = "models/messages_adaption_v2.joblib", "models/messages_adaption_v2_extra.joblib"


def pipe():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    from .message_model import clean
    return make_pipeline(make_union(TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                                    TfidfVectorizer(preprocessor=clean, token_pattern=r"\S+", ngram_range=(1, 4), min_df=2, sublinear_tf=True)), LogisticRegression(alpha=.05, max_iter=3000, class_weight="balanced"))


def train(old, new):
    """old, new: accepted rows with a `message` column. Returns (drop-in model, extra model). The drop-in has the same two parts as models/messages.joblib."""
    rep = new[new.kind != "not a report"]; both = pd.concat([old, rep])
    main = {f: pipe().fit(both.message, both[f]) for f in ("observation", "confidence")}
    r = pd.concat([old.assign(y="report"), new.assign(y=np.where(new.kind == "not a report", "not a report", "report"))])
    t = pd.concat([old.assign(y="usable"), rep.assign(y=np.where(rep.minutes_ago.isna(), "unclear", "usable"))])
    return main, {"report": pipe().fit(r.message, r.y), "time": pipe().fit(t.message, t.y)}


def where_when(m):
    """Place and time from the project's reading rules, with either version of reports_text."""
    from . import reports_text as rt
    t = rt.tidy(m)
    if hasattr(rt, "place"):
        cell, rest = rt.place(t); return {"cell": None if cell is None else f"C{int(cell):04d}", "minutes_ago": None if cell is None else rt.minutes(rest)}
    r = rt.parse(t + " smoke") or {}; return {"cell": r.get("cell"), "minutes_ago": r.get("minutes_ago")}


def read_hard(m, main, extra):
    """Like message_model.read, but answers None for "not a report" and minutes_ago None when the message gives no usable time."""
    m = str(m); r = where_when(m)
    if r["cell"] is None or not re.search(SEEN2, m.lower()) or extra["report"].predict([m])[0] == "not a report": return None
    p = {f: main[f].predict_proba([m])[0] for f in main}; out = r | {f: str(main[f].classes_[p[f].argmax()]) for f in main} | {"model_certainty": round(float(min(q.max() for q in p.values())), 2)}
    t = times_in(m)
    if len(t) == 1 and out["minutes_ago"] == 0: out["minutes_ago"] = t.pop()
    elif not t and extra["time"].predict([m])[0] == "unclear": out["minutes_ago"] = None
    return out


def grade(d, reader):
    """Scores on hard rows. For a report every fact must match; for a non-report the reader must answer None."""
    P = [reader(m) for m in d.message]; ok = []; miss = false = alarm = 0; obs = []; tm = []; cf = []
    for p, x in zip(P, d.itertuples()):
        if x.kind == "not a report": ok.append(p is None); false += p is not None; alarm += bool(p) and p["observation"] in ("flames", "smoke"); continue
        q = p or {}; o = q.get("observation") == x.observation; ago = None if pd.isna(x.minutes_ago) else int(x.minutes_ago); t = p is not None and q.get("minutes_ago") == ago; c = q.get("confidence") == x.confidence
        obs.append(o); tm.append(t); cf.append(c); ok.append(o and t and c and q.get("cell") == x.cell); miss += x.observation == "flames" and q.get("observation") in ("clear", "burnt")
    n = int((d.kind == "not a report").sum()); m = lambda v: round(float(np.mean(v)), 3) if len(v) else None
    return dict(messages=len(d), sighting=m(obs), time=m(tm), sure=m(cf), non_reports_refused=f"{n - false}/{n}", non_reports_read_as_fire=f"{alarm}/{n}", live_fires_read_as_none_or_out=f"{miss}/{int((d.observation == 'flames').sum())}", all_correct=m(ok))


def round_trip(d):
    """d: rows with `english`, Adaption's own translation of the message back to English. The English checker reads that copy.
    A row whose translation no longer matches the facts is rejected. This catches errors, but it does not replace a native speaker."""
    return [why_not(x, str(x.english)) if isinstance(x.english, str) else "no translation" for x in d.assign(lang="en").itertuples()]


def old_rows():
    """The 1,698 accepted simple messages, split the same way as message_model.main: (train, held back)."""
    from .reports_text import OUT, verify
    up, ad = pd.read_csv(OUT / "full_upload.csv"), pd.read_csv(OUT / "full_adapted.csv")
    v = verify(up.merge(ad[["row_id", "enhanced_completion"]].rename(columns={"enhanced_completion": "new"}), on="row_id")); good = v[v.rejected_because == ""].assign(message=lambda x: x.new)
    hold = good.sample(frac=.2, random_state=0); return good.drop(hold.index), hold


def same_as_a_test(train_messages, test_messages, limit=.85):
    """True for each training message whose wording is nearly the same as a test message, so it can be left out."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from .message_model import clean
    v = TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 4)).fit(list(test_messages)); s = (v.transform(train_messages) @ v.transform(test_messages).T).max(1).toarray().ravel()
    return s > limit


def join(name):
    """Fact sheets of one run with the message Adaption wrote for each."""
    from .reports_text import OUT
    f = pd.read_csv(OUT / f"hard/{name}_facts.csv", keep_default_na=False).assign(minutes_ago=lambda d: pd.to_numeric(d.minutes_ago).astype("Int64")); a = pd.read_csv(OUT / f"hard/{name}_adapted.csv")
    return f.merge(a[["row_id", "enhanced_completion"]].rename(columns={"enhanced_completion": "new"}), on="row_id")


AGO = r"\bago\b|\bback\b|before|earlier|pehle|pahle|pahile|munn?ad|munn|mun\b|since|पहले|पूर्व|முன்"
LIMITS = dict(overrule=.9, refuse=.5, speak=.9)                            # chosen by 5-fold cross-validation over training states; no test row was used


def opinion(m, main, extra):
    """What the parts trained on hard Adaption rows say about one message."""
    m = str(m); pr = lambda c: dict(zip(map(str, c.classes_), c.predict_proba([m])[0]))
    return dict(seen=pr(main["observation"]), sure=pr(main["confidence"]), no_report=pr(extra["report"])["not a report"], unclear=pr(extra["time"])["unclear"])


def settle(m, r, o, overrule=.9, refuse=.5, speak=.9, use_time=True):
    """Join the rules' answer r (or None) with the opinion o. Safe side first: a doubt between fire and no fire is answered with fire, marked uncertain."""
    best = max(o["seen"], key=o["seen"].get); p = o["seen"][best]
    if r is None:                                                         # the rules gave up: speak only when the model is sure it is a live fire or smoke
        cell = where_when(m)["cell"]
        if cell is None or o["no_report"] > 1 - speak or best not in ("flames", "smoke") or p < speak: return None
        r = dict(cell=cell, minutes_ago=0, observation=best, confidence=max(o["sure"], key=o["sure"].get), model_certainty=.5)
    elif o["no_report"] > refuse: return None
    elif best != r["observation"]:
        r = r | dict(model_certainty=min(r.get("model_certainty") or .5, .5)) | (dict(observation=best) if p >= overrule and (r["observation"] != "flames") else {})
    if r["minutes_ago"] == 0 and use_time:
        t = times_in(m)
        if len(t) == 1 and max(t) <= 720 and re.search(AGO, str(m).lower()): r = r | dict(minutes_ago=t.pop())
        elif not t and o["unclear"] > .5: r = r | dict(minutes_ago=None)
    return r


def with_rules(m, rules, main, extra, **limits):
    """Rules first, then the parts trained on hard Adaption rows. `rules` is any reader with the same answer format, such as message_model.read.
    The model may raise a clear, burnt or smoke answer to flames when it is sure; it can never argue flames away."""
    return settle(str(m), rules(str(m)), opinion(m, main, extra), **(LIMITS | limits))


_parts = None


def read(m):
    """Drop-in for message_model.read: the project's rules plus the parts trained on hard Adaption rows. None means a person must handle it."""
    global _parts
    from . import message_model as mm
    if _parts is None:
        import joblib
        from .preprocess import ROOT
        _parts = joblib.load(ROOT / MODEL), joblib.load(ROOT / EXTRA)
    return with_rules(m, lambda q: mm.read(q, _parts[0]), *_parts)


def collect(names):
    """Check every run. Returns all rows, training rows and held-back rows. Rows close to a test message, and languages our code cannot read, are kept out of training."""
    from .reports_text import OUT
    v = pd.concat([check(join(n).assign(run=n)) for n in names]).reset_index(drop=True); v["held"] = v.held.astype(str) == "True"
    test = list(pd.read_csv(OUT / "outside_test.csv").message) + list(v[v.held & (v.rejected_because == "")].new); test += list(pd.read_csv(OUT / "handwritten_test.csv").message.dropna())
    ok = (v.rejected_because == "") & ~v.held & ~v.lang.isin(list(MORE_LANGS)); close = np.zeros(len(v), bool); close[np.flatnonzero(ok)] = same_as_a_test(v[ok].new, test)
    if (OUT / "hard_left_out.txt").exists(): close |= v.row_id.isin((OUT / "hard_left_out.txt").read_text().split())     # rows that came out close to one of the attack messages
    v["use"] = np.select([v.rejected_because != "", v.lang.isin(list(MORE_LANGS)), v.held, close], ["rejected", "not used: our code cannot check this language", "test", "not used: too close to a test message"], "train")
    g = v.assign(message=v.new.astype(str)); return v, g[g.use == "train"], g[g.use == "test"]


def main():
    import json
    import sys
    import joblib
    from . import message_model as mm
    from .preprocess import REPORTS, ROOT
    from .reports_text import OUT
    v, tr, te = collect(sys.argv[1:]); old, back = old_rows(); a, b = train(old, tr); before = mm.fit(old)
    readers = {"old model": lambda m: mm.read(m, before), "new model in the same reader": lambda m: mm.read(m, a), "new model with report and time parts": lambda m: read_hard(m, a, b), "current rules, then the new parts": lambda m: with_rules(m, lambda q: mm.read(q, a), a, b)}
    out = pd.read_csv(OUT / "outside_test.csv"); rep = {"rows_checked": len(v), "use": v.use.value_counts().to_dict(), "reject_reasons": v[v.rejected_because != ""].rejected_because.value_counts().to_dict(),
        "trained_on": {"simple": len(old), "hard": len(tr)}, "scores": {n: {"hard rows held back (new wordings)": grade(te, f), "simple Adaption rows held back": mm.score(back, f)["all_correct"], "outside_test, 30": mm.score(out, f)["all_correct"]} for n, f in readers.items()}}
    v.drop(columns=["time_words"]).to_csv(OUT / "hard_checked.csv", index=False)
    a, b = train(pd.concat([old, back]), tr); joblib.dump(a, ROOT / MODEL); joblib.dump(b, ROOT / EXTRA)      # the saved files also learn from the simple held-back rows, never from the hard ones
    (REPORTS / "adaption_hard.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    from fireline.adaption_hard import main as run        # saved models must name this module, not __main__
    run()
