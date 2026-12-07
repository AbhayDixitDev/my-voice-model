//! Text front-end: decides per sentence whether the English or the Hindi model speaks it,
//! and turns Roman Hinglish / English words inside Hindi into Devanagari the Hindi model can read.
//!
//! * Devanagari sentence          -> Hindi model (Latin words inside are transliterated)
//! * Roman sentence, Hinglish     -> Hindi model, every word transliterated to Devanagari
//! * Roman sentence, English      -> English model, unchanged
//!
//! English words are converted with the CMU Pronouncing Dictionary (ARPAbet -> Devanagari),
//! Hinglish words with a hand-made dictionary plus phonetic rules.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Lang { En, Hi }

impl Lang {
    pub fn dir(self) -> &'static str { match self { Lang::En => "english", Lang::Hi => "hindi" } }
}

/// What kind of text a sentence is. Decides the voice reference: a voice can have a separate
/// recording for each kind (`name.english.wav`, `name.hindi.wav`, `name.hinglish.wav`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind { English, Hindi, Hinglish }

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::English, Kind::Hindi, Kind::Hinglish];
    pub fn slot(self) -> &'static str { match self { Kind::English => "english", Kind::Hindi => "hindi", Kind::Hinglish => "hinglish" } }
    /// The model that speaks this kind of text.
    pub fn lang(self) -> Lang { match self { Kind::English => Lang::En, _ => Lang::Hi } }
    pub fn from_slot(s: &str) -> Option<Kind> { Kind::ALL.into_iter().find(|k| k.slot() == s) }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Segment { pub lang: Lang, pub kind: Kind, pub text: String }

// ------------------------------------------------------------------ pronouncing dictionary

/// Sorted "word\tPHONES" lines, loaded lazily (about 3 MB, only when an English word must be
/// spoken by the Hindi model).
struct Cmu { text: std::borrow::Cow<'static, str>, starts: Vec<u32> }
static CMU: OnceLock<RwLock<Option<Cmu>>> = OnceLock::new();

/// Point the front-end at `cmudict.txt` (call once at start-up). Missing file = rules only.
pub fn load_dictionary(path: &std::path::Path) {
    if let Ok(text) = std::fs::read_to_string(path) { set_dictionary(std::borrow::Cow::Owned(text)); }
}

/// Use a dictionary embedded in the binary (no copy, no file needed).
pub fn load_dictionary_static(text: &'static str) { set_dictionary(std::borrow::Cow::Borrowed(text)); }

fn set_dictionary(text: std::borrow::Cow<'static, str>) {
    let cell = CMU.get_or_init(|| RwLock::new(None));
    let mut starts = vec![0u32];
    for (i, b) in text.bytes().enumerate() { if b == b'\n' && i + 1 < text.len() { starts.push(i as u32 + 1); } }
    *cell.write().unwrap() = Some(Cmu { text, starts });
}

fn cmu_lookup(word: &str) -> Option<String> {
    let g = CMU.get()?.read().ok()?;
    let c = g.as_ref()?;
    let line = |i: usize| {
        let s = c.starts[i] as usize;
        let e = c.text[s..].find('\n').map_or(c.text.len(), |e| s + e);
        &c.text[s..e]
    };
    let (mut lo, mut hi) = (0usize, c.starts.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let l = line(mid);
        let w = l.split('\t').next().unwrap_or("");
        match w.cmp(word) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return l.split('\t').nth(1).map(str::to_string),
        }
    }
    None
}

// ------------------------------------------------------------------ ARPAbet -> Devanagari

fn arpabet_to_deva(phones: &str) -> String {
    // (independent vowel, matra)
    fn vowel(p: &str) -> Option<(&'static str, &'static str)> {
        Some(match p {
            "AA" => ("आ", "ा"), "AE" => ("ऐ", "ै"), "AH" => ("अ", ""), "AO" => ("ऑ", "ॉ"),
            "AW" => ("आउ", "ाउ"), "AY" => ("आइ", "ाइ"), "EH" => ("ए", "े"), "ER" => ("अर", "र"),
            "EY" => ("ए", "े"), "IH" => ("इ", "ि"), "IY" => ("ई", "ी"), "OW" => ("ओ", "ो"),
            "OY" => ("ऑय", "ॉय"), "UH" => ("उ", "ु"), "UW" => ("ऊ", "ू"),
            _ => return None,
        })
    }
    fn cons(p: &str) -> Option<&'static str> {
        Some(match p {
            "B" => "ब", "CH" => "च", "D" => "ड", "DH" => "द", "F" => "फ़", "G" => "ग", "HH" => "ह",
            "JH" => "ज", "K" => "क", "L" => "ल", "M" => "म", "N" => "न", "NG" => "ङ", "P" => "प",
            "R" => "र", "S" => "स", "SH" => "श", "T" => "ट", "TH" => "थ", "V" => "व", "W" => "व",
            "Y" => "य", "Z" => "ज़", "ZH" => "ज़",
            _ => return None,
        })
    }
    let ps: Vec<String> = phones.split_whitespace().map(|p| p.trim_end_matches(|c: char| c.is_ascii_digit()).to_string()).collect();
    let mut out = String::new();
    let mut prev_cons = false; // last thing written is a bare consonant (inherent 'a' or needs virama)
    for (i, p) in ps.iter().enumerate() {
        if let Some((ind, matra)) = vowel(p) {
            if prev_cons {
                if p == "ER" { out.push_str("र"); } else { out.push_str(matra); }
            } else {
                out.push_str(ind);
            }
            prev_cons = false;
        } else if let Some(c) = cons(p) {
            if prev_cons { out.push('्'); }
            // NG before K/G -> anusvara, e.g. function -> फ़ंक्शन
            if p == "NG" {
                let next_kg = ps.get(i + 1).map_or(false, |n| n == "K" || n == "G");
                if next_kg && !out.is_empty() { if out.ends_with('्') { out.pop(); } out.push('ं'); prev_cons = false; continue; }
                out.push_str("ंग"); prev_cons = false; continue;
            }
            out.push_str(c);
            prev_cons = true;
        }
    }
    out
}

// ------------------------------------------------------------------ Hinglish dictionary

/// Common Hinglish words. `true` marks words that are also normal English words
/// (they don't count as evidence that a sentence is Hinglish).
const HINGLISH: &[(&str, &str, bool)] = &[
    ("aaj","आज",false),("aj","आज",false),("kal","कल",false),("abhi","अभी",false),("ab","अब",false),("phir","फिर",false),("fir","फिर",false),
    ("hai","है",false),("hain","हैं",false),("hei","है",false),("ho","हो",false),("hoon","हूँ",false),("hu","हूँ",false),("hun","हूँ",false),("tha","था",false),("thi","थी",false),("the","थे",true),("thhe","थे",false),
    ("main","मैं",true),("mai","मैं",false),("mein","में",false),("me","में",true),("mujhe","मुझे",false),("mujhse","मुझसे",false),("mera","मेरा",false),("meri","मेरी",false),("mere","मेरे",false),
    ("hum","हम",true),("hame","हमें",false),("hamein","हमें",false),("humein","हमें",false),("humko","हमको",false),("hamara","हमारा",false),("hamari","हमारी",false),("hamare","हमारे",false),
    ("tum","तुम",false),("tumhe","तुम्हें",false),("tumhara","तुम्हारा",false),("tumhari","तुम्हारी",false),("tu","तू",false),("tera","तेरा",false),("teri","तेरी",false),("tere","तेरे",false),
    ("aap","आप",false),("ap","आप",false),("aapko","आपको",false),("aapka","आपका",false),("aapki","आपकी",false),("aapke","आपके",false),
    ("yeh","यह",false),("ye","ये",true),("yah","यह",false),("woh","वो",false),("wo","वो",false),("vo","वो",false),("voh","वो",false),("ve","वे",false),("is","इस",true),("isme","इसमें",false),("isko","इसको",false),("iska","इसका",false),("iski","इसकी",false),("iske","इसके",false),("isse","इससे",false),
    ("us","उस",true),("usko","उसको",false),("uska","उसका",false),("uski","उसकी",false),("uske","उसके",false),("unka","उनका",false),("unki","उनकी",false),("unke","उनके",false),("unko","उनको",false),("inka","इनका",false),
    ("ka","का",false),("ki","की",false),("ke","के",false),("ko","को",false),("se","से",false),("par","पर",true),("pe","पे",false),("tak","तक",false),("liye","लिए",false),("lie","लिए",true),("wala","वाला",false),("wali","वाली",false),("wale","वाले",false),("vala","वाला",false),
    ("aur","और",false),("or","और",true),("ya","या",false),("lekin","लेकिन",false),("par","पर",true),("magar","मगर",false),("kyunki","क्योंकि",false),("kyuki","क्योंकि",false),("kyonki","क्योंकि",false),("isliye","इसलिए",false),("toh","तो",false),("to","तो",true),("bhi","भी",false),("hi","ही",true),("na","ना",false),("nahi","नहीं",false),("nahin","नहीं",false),("nhi","नहीं",false),("mat","मत",true),
    ("kya","क्या",false),("kyaa","क्या",false),("kyun","क्यों",false),("kyu","क्यों",false),("kyon","क्यों",false),("kaise","कैसे",false),("kaisa","कैसा",false),("kaisi","कैसी",false),("kab","कब",false),("kahan","कहाँ",false),("kaha","कहा",false),("kaun","कौन",false),("kon","कौन",false),("kitna","कितना",false),("kitni","कितनी",false),("kitne","कितने",false),("jab","जब",false),("tab","तब",true),("jaise","जैसे",false),("jaisa","जैसा",false),("waise","वैसे",false),("agar","अगर",false),("to","तो",true),
    ("karo","करो",false),("karna","करना",false),("karne","करने",false),("karte","करते",false),("karta","करता",false),("karti","करती",false),("kar","कर",false),("kiya","किया",false),("kiye","किए",false),("ki","की",false),("karenge","करेंगे",false),("karega","करेगा",false),("karegi","करेगी",false),("karein","करें",false),("kare","करे",false),("karke","करके",false),
    ("hota","होता",false),("hoti","होती",false),("hote","होते",false),("hona","होना",false),("hua","हुआ",false),("hui","हुई",false),("hue","हुए",false),("hoga","होगा",false),("hogi","होगी",false),("honge","होंगे",false),("jayega","जाएगा",false),("jaayega","जाएगा",false),("jaega","जाएगा",false),
    ("jao","जाओ",false),("jana","जाना",false),("jaana","जाना",false),("jaate","जाते",false),("jata","जाता",false),("jaata","जाता",false),("jati","जाती",false),("gaya","गया",false),("gayi","गई",false),("gaye","गए",false),("chalo","चलो",false),("chaliye","चलिए",false),("chalte","चलते",false),("chal","चल",false),
    ("dekho","देखो",false),("dekhiye","देखिए",false),("dekhte","देखते",false),("dekh","देख",false),("dekha","देखा",false),("dekhna","देखना",false),("samjho","समझो",false),("samjhe","समझे",false),("samjha","समझा",false),("samjhenge","समझेंगे",false),("samajh","समझ",false),("samjh","समझ",false),("samjhna","समझना",false),("samjhte","समझते",false),
    ("sikho","सीखो",false),("seekho","सीखो",false),("sikhenge","सीखेंगे",false),("seekhenge","सीखेंगे",false),("sikhna","सीखना",false),("seekhna","सीखना",false),("bolo","बोलो",false),("bol","बोल",false),("bola","बोला",false),("bolte","बोलते",false),("bata","बता",false),("batao","बताओ",false),("bataiye","बताइए",false),("bataunga","बताऊँगा",false),("batata","बताता",false),
    ("do","दो",true),("de","दे",false),("diya","दिया",false),("dena","देना",false),("dete","देते",false),("lo","लो",true),("le","ले",false),("liya","लिया",false),("lena","लेना",false),("lete","लेते",false),("rakho","रखो",false),("rakh","रख",false),("rakhna","रखना",false),
    ("raha","रहा",false),("rahi","रही",false),("rahe","रहे",false),("rahta","रहता",false),("rehta","रहता",false),("rehna","रहना",false),("sakta","सकता",false),("sakti","सकती",false),("sakte","सकते",false),("chahiye","चाहिए",false),("chaiye","चाहिए",false),("chahta","चाहता",false),("chahte","चाहते",false),("pata","पता",false),("mil","मिल",false),("milta","मिलता",false),("milega","मिलेगा",false),
    ("acha","अच्छा",false),("accha","अच्छा",false),("achha","अच्छा",false),("acchi","अच्छी",false),("achhi","अच्छी",false),("ache","अच्छे",false),("acche","अच्छे",false),("bura","बुरा",false),("bahut","बहुत",false),("bohot","बहुत",false),("bahot","बहुत",false),("zyada","ज़्यादा",false),("jyada","ज़्यादा",false),("kam","कम",false),("thoda","थोड़ा",false),("thodi","थोड़ी",false),("sab","सब",false),("sabse","सबसे",false),("sabhi","सभी",false),("kuch","कुछ",false),("koi","कोई",false),("har","हर",false),
    ("bada","बड़ा",false),("badi","बड़ी",false),("bade","बड़े",false),("chhota","छोटा",false),("chota","छोटा",false),("chhoti","छोटी",false),("naya","नया",false),("nayi","नई",false),("purana","पुराना",false),("sahi","सही",false),("galat","ग़लत",false),("asaan","आसान",false),("aasan","आसान",false),("mushkil","मुश्किल",false),("bilkul","बिल्कुल",false),("ekdum","एकदम",false),("sach","सच",false),("seedha","सीधा",false),("sidha","सीधा",false),
    ("dost","दोस्त",false),("doston","दोस्तों",false),("dosto","दोस्तों",false),("bhai","भाई",false),("log","लोग",true),("logon","लोगों",false),("logo","लोगों",true),("bachche","बच्चे",false),("ghar","घर",false),("kaam","काम",false),("baat","बात",false),("baatein","बातें",false),("cheez","चीज़",false),("chiz","चीज़",false),("tarah","तरह",false),("tarika","तरीका",false),("tareeka","तरीका",false),("matlab","मतलब",false),("sawal","सवाल",false),("jawab","जवाब",false),
    ("din","दिन",true),("raat","रात",false),("samay","समय",false),("waqt","वक़्त",false),("saal","साल",false),("paisa","पैसा",false),("paise","पैसे",false),("duniya","दुनिया",false),("zindagi","ज़िंदगी",false),("jindagi","ज़िंदगी",false),("kahani","कहानी",false),("film","फ़िल्म",true),("bhasha","भाषा",false),("shabd","शब्द",false),
    ("ek","एक",false),("teen","तीन",true),("char","चार",true),("paanch","पाँच",false),("panch","पाँच",false),("chhe","छह",false),("saat","सात",false),("aath","आठ",false),("nau","नौ",false),("das","दस",false),("pehla","पहला",false),("pehle","पहले",false),("pahle","पहले",false),("doosra","दूसरा",false),("dusra","दूसरा",false),("baad","बाद",false),("andar","अंदर",false),("bahar","बाहर",false),("upar","ऊपर",false),("neeche","नीचे",false),("niche","नीचे",false),("saath","साथ",false),("sath","साथ",false),("bina","बिना",false),("yahan","यहाँ",false),("yaha","यहाँ",false),("wahan","वहाँ",false),("waha","वहाँ",false),
    ("namaste","नमस्ते",false),("namaskar","नमस्कार",false),("shukriya","शुक्रिया",false),("dhanyawad","धन्यवाद",false),("haan","हाँ",false),("han","हाँ",false),("ji","जी",false),("arre","अरे",false),("are","अरे",true),("yaar","यार",false),("yar","यार",false),("bas","बस",false),("sirf","सिर्फ़",false),("shuru","शुरू",false),("khatam","ख़त्म",false),("jaldi","जल्दी",false),("dheere","धीरे",false),
    ("video","वीडियो",true),("channel","चैनल",true),("subscribe","सब्सक्राइब",true),("like","लाइक",true),("comment","कमेंट",true),("share","शेयर",true),
    // Hindi words that are also English words: inside a Hinglish sentence the Hindi reading wins
    // (otherwise "lag raha hai" is read as "leg", "dil se suno" as "sun").
    ("lag","लग",true),("laga","लगा",false),("lagi","लगी",false),("lage","लगे",false),("lagta","लगता",false),("lagti","लगती",false),("lagte","लगते",false),("lagega","लगेगा",false),("lagegi","लगेगी",false),("lagna","लगना",false),
    ("sun","सुन",true),("suno","सुनो",false),("suna","सुना",false),("sunte","सुनते",false),("sunkar","सुनकर",false),("man","मन",true),("door","दूर",true),("pal","पल",true),("rang","रंग",true),("dam","दम",true),("tan","तन",true),("dhan","धन",false),
    ("ban","बन",true),("bana","बना",false),("bani","बनी",false),("bane","बने",false),("banta","बनता",false),("banana","बनाना",true),("banaya","बनाया",false),("banake","बनाके",false),
    ("beta","बेटा",true),("beti","बेटी",false),("pita","पिता",true),("mata","माता",false),("maa","माँ",false),("papa","पापा",true),("bat","बात",true),("bal","बल",true),("mar","मर",true),("mara","मरा",false),("so","सो",true),("sona","सोना",false),("gaye","गए",false),
    ("pi","पी",true),("piyo","पियो",false),("pina","पीना",false),("peena","पीना",false),("pita","पिता",true),
    ("banane","बनाने",false),("banata","बनाता",false),("banati","बनाती",false),("banate","बनाते",false),("lana","लाना",false),("laana","लाना",false),("lao","लाओ",false),("laya","लाया",false),
    ("padh","पढ़",false),("padhna","पढ़ना",false),("padhte","पढ़ते",false),("padha","पढ़ा",false),("padhai","पढ़ाई",false),("likh","लिख",false),("likhna","लिखना",false),("likha","लिखा",false),
    ("mann","मन",false),("usme","उसमें",false),("usmein","उसमें",false),("unme","उनमें",false),("unmein","उनमें",false),("khidki","खिड़की",false),("ladka","लड़का",false),("ladki","लड़की",false),("badhiya","बढ़िया",false),
    ("thik","ठीक",false),("theek","ठीक",false),("mahina","महीना",false),("mahine","महीने",false),("apna","अपना",false),("apne","अपने",false),("apni","अपनी",false),("dono","दोनों",false),("sirf","सिर्फ़",false),("zaroor","ज़रूर",false),("jaroor","ज़रूर",false),
    ("lamba","लंबा",false),("lambi","लंबी",false),("lambe","लंबे",false),("kamra","कमरा",false),("kamre","कमरे",false),("rona","रोना",false),("roti","रोटी",false),("rani","रानी",false),("raja","राजा",false),("chai","चाय",true),("samosa","समोसा",true),("jaan","जान",false),("jan","जन",true),("dil","दिल",true),("pyaar","प्यार",false),("pyar","प्यार",false),
];

// ------------------------------------------------------------------ common English words

/// Everyday English words (SCOWL sizes 10-50, no proper names; see assets/SCOWL_LICENSE).
/// Only these get the English (CMU) pronunciation inside Hindi/Hinglish text: the CMU
/// dictionary also lists surnames and rare words ("lambe", "jana", "kamra"), which would
/// otherwise hijack ordinary Hindi words.
const COMMON_EN: &str = include_str!("../assets/common_en.txt");

fn is_common_english(w: &str) -> bool {
    static S: OnceLock<std::collections::HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| COMMON_EN.lines().map(str::trim).filter(|l| !l.is_empty()).collect()).contains(w)
}

fn hinglish() -> &'static HashMap<&'static str, (&'static str, bool)> {
    static M: OnceLock<HashMap<&'static str, (&'static str, bool)>> = OnceLock::new();
    M.get_or_init(|| HINGLISH.iter().map(|&(r, d, amb)| (r, (d, amb))).collect())
}

/// Phonetic rules for a Roman Hindi word not in the dictionary.
fn roman_hindi_to_deva(w: &str) -> String {
    const CONS: &[(&str, &str)] = &[
        ("chh","छ"),("kh","ख"),("gh","घ"),("ch","च"),("jh","झ"),("th","थ"),("dh","ध"),("ph","फ"),("bh","भ"),("sh","श"),
        ("k","क"),("g","ग"),("c","क"),("j","ज"),("t","त"),("d","द"),("n","न"),("p","प"),("b","ब"),("m","म"),("y","य"),
        ("r","र"),("l","ल"),("v","व"),("w","व"),("s","स"),("h","ह"),("f","फ़"),("z","ज़"),("q","क"),("x","क्स"),
    ];
    const VOW: &[(&str, &str, &str)] = &[ // roman, independent, matra
        ("aa","आ","ा"),("ai","ऐ","ै"),("au","औ","ौ"),("ee","ई","ी"),("ii","ई","ी"),("oo","ऊ","ू"),("ou","औ","ौ"),
        ("a","अ",""),("i","इ","ि"),("u","उ","ु"),("e","ए","े"),("o","ओ","ो"),
    ];
    let s = w.to_lowercase();
    let b = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    let mut prev_cons = false;
    let mut prev_r: &str = "";      // previous consonant (roman), for geminates
    let mut seen_vowel = false;     // a vowel has been written in this word
    while i < b.len() {
        let rest = &s[i..];
        if let Some(&(r, ind, mat)) = VOW.iter().find(|(r, _, _)| rest.starts_with(r)) {
            let at_end = i + r.len() == b.len();
            if prev_cons {
                // word-final short a/i are long in Hinglish spelling: kya, raha, ki, nahi
                out.push_str(match (r, at_end) { ("a", true) if out.chars().count() > 1 => "ा", ("i", true) => "ी", _ => mat });
            } else {
                out.push_str(ind);
            }
            prev_cons = false;
            seen_vowel = true;
            i += r.len();
            continue;
        }
        if let Some(&(r, d)) = CONS.iter().find(|(r, _)| rest.starts_with(r)) {
            let next = &s[i + r.len()..];
            let next_is_cons = !next.is_empty() && !VOW.iter().any(|(v, _, _)| next.starts_with(v));
            // n / m before another consonant after a vowel -> anusvara (samjhenge -> समझेंगे)
            let nasal_ok = match r {
                "n" => !next.starts_with('h') && !next.starts_with('y'),
                "m" => next.starts_with('p') || next.starts_with('b'), // only before labials: sampark, ambar
                _ => false,
            };
            if nasal_ok && !prev_cons && !out.is_empty() && next_is_cons {
                out.push('ं'); i += 1; continue;
            }
            if prev_cons {
                // Hindi spelling keeps the inherent 'a' between most consonants (the reader drops
                // it): chalta -> चलता, apne -> अपने, karke -> करके. A real conjunct (virama) only:
                //   word-initial cluster (kya, pyaar, swagat), doubled consonant (pakka, bachche),
                //   y / r / v as the second consonant (satya, mitra), or a word-final cluster (sampark).
                let geminate = r == prev_r;
                let word_final = next.is_empty();
                if geminate && word_final { i += r.len(); continue; } // mann -> मन
                if !seen_vowel || geminate || matches!(r, "y" | "r" | "v" | "w") || word_final { out.push('्'); }
            }
            out.push_str(d);
            prev_cons = true;
            prev_r = r;
            i += r.len();
            continue;
        }
        i += rest.chars().next().map_or(1, |c| c.len_utf8()); // skip anything else
    }
    out
}

fn looks_hinglish(w: &str) -> bool {
    ["aa", "ee", "oo", "kh", "gh", "bh", "dh", "jh", "chh"].iter().any(|p| w.contains(p))
}

/// One Latin word -> Devanagari, for the Hindi model.
pub fn latin_word_to_deva(word: &str) -> String {
    let lw = word.to_lowercase();
    if let Some(&(d, _)) = hinglish().get(lw.as_str()) { return d.to_string(); }
    if lw.chars().all(|c| c.is_ascii_digit()) { return number_to_hindi(lw.parse().unwrap_or(0)); }
    // everyday English words keep their English sound (meeting, school, need), everything else
    // is read as Roman Hindi
    if is_common_english(&lw) {
        if let Some(p) = cmu_lookup(&lw) { return arpabet_to_deva(&p); }
    }
    if !looks_hinglish(&lw) {
        // acronyms like API, HTML: spell the letters
        if word.len() <= 5 && word.chars().all(|c| c.is_ascii_uppercase()) {
            return word.chars().filter_map(|c| cmu_lookup(&c.to_ascii_lowercase().to_string())).map(|p| arpabet_to_deva(&p)).collect::<Vec<_>>().join(" ");
        }
    }
    roman_hindi_to_deva(&lw)
}

// ------------------------------------------------------------------ numbers (Hindi)

const HI_0_99: [&str; 100] = [
    "शून्य","एक","दो","तीन","चार","पाँच","छह","सात","आठ","नौ","दस","ग्यारह","बारह","तेरह","चौदह","पंद्रह","सोलह","सत्रह","अठारह","उन्नीस",
    "बीस","इक्कीस","बाईस","तेईस","चौबीस","पच्चीस","छब्बीस","सत्ताईस","अट्ठाईस","उनतीस","तीस","इकतीस","बत्तीस","तैंतीस","चौंतीस","पैंतीस","छत्तीस","सैंतीस","अड़तीस","उनतालीस",
    "चालीस","इकतालीस","बयालीस","तैंतालीस","चवालीस","पैंतालीस","छियालीस","सैंतालीस","अड़तालीस","उनचास","पचास","इक्यावन","बावन","तिरपन","चौवन","पचपन","छप्पन","सत्तावन","अट्ठावन","उनसठ",
    "साठ","इकसठ","बासठ","तिरसठ","चौंसठ","पैंसठ","छियासठ","सड़सठ","अड़सठ","उनहत्तर","सत्तर","इकहत्तर","बहत्तर","तिहत्तर","चौहत्तर","पचहत्तर","छिहत्तर","सतहत्तर","अठहत्तर","उन्यासी",
    "अस्सी","इक्यासी","बयासी","तिरासी","चौरासी","पचासी","छियासी","सत्तासी","अट्ठासी","नवासी","नब्बे","इक्यानबे","बानबे","तिरानबे","चौरानबे","पंचानबे","छियानबे","सत्तानबे","अट्ठानबे","निन्यानबे",
];

pub fn number_to_hindi(n: u64) -> String {
    if n < 100 { return HI_0_99[n as usize].to_string(); }
    let mut parts = Vec::new();
    let mut n = n;
    for (div, name) in [(10_000_000u64, "करोड़"), (100_000, "लाख"), (1000, "हज़ार"), (100, "सौ")] {
        if n >= div {
            parts.push(format!("{} {name}", number_to_hindi(n / div)));
            n %= div;
        }
    }
    if n > 0 { parts.push(HI_0_99[n as usize].to_string()); }
    parts.join(" ")
}

// ------------------------------------------------------------------ routing

fn is_deva(c: char) -> bool { ('\u{0900}'..='\u{097F}').contains(&c) }

/// Split into sentences, keeping their end punctuation.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let cs: Vec<char> = text.chars().collect();
    for (i, &c) in cs.iter().enumerate() {
        cur.push(c);
        let end = matches!(c, '.' | '!' | '?' | '।' | '॥' | '\n');
        let next_ws = cs.get(i + 1).map_or(true, |n| n.is_whitespace() || *n == '"');
        let ellipsis = c == '.' && cs.get(i + 1) == Some(&'.');
        if end && next_ws && !ellipsis {
            if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
    out
}

/// Classify a Roman-script sentence: is it Hinglish?
pub fn is_hinglish(sentence: &str) -> bool {
    let words: Vec<String> = sentence.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect();
    if words.is_empty() { return false; }
    let strong = words.iter().filter(|w| matches!(hinglish().get(w.as_str()), Some((_, false)))).count();
    strong >= 2 || (strong >= 1 && words.len() <= 4) || strong * 4 >= words.len()
}

/// Rewrite a sentence for the Hindi model: every Latin word / number becomes Devanagari.
pub fn to_devanagari(sentence: &str) -> String {
    let mut out = String::new();
    let mut word = String::new();
    let flush = |w: &mut String, out: &mut String| {
        if w.is_empty() { return; }
        if w.chars().any(|c| c.is_ascii_alphanumeric()) { out.push_str(&latin_word_to_deva(w)); } else { out.push_str(w); }
        w.clear();
    };
    for c in sentence.chars() {
        if c.is_ascii_alphanumeric() || (c == '\'' && !word.is_empty()) { word.push(c); }
        else { flush(&mut word, &mut out); out.push(c); }
    }
    flush(&mut word, &mut out);
    out
}

/// Text -> list of (language, text) segments in reading order.
pub fn route(text: &str) -> Vec<Segment> {
    let mut segs: Vec<Segment> = Vec::new();
    for s in sentences(text) {
        let kind = if s.chars().any(is_deva) { Kind::Hindi } else if is_hinglish(&s) { Kind::Hinglish } else { Kind::English };
        let t = if kind == Kind::English { s.clone() } else { to_devanagari(&s) };
        match segs.last_mut() {
            Some(last) if last.kind == kind => { last.text.push(' '); last.text.push_str(&t); }
            _ => segs.push(Segment { lang: kind.lang(), kind, text: t }),
        }
    }
    segs
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routing() {
        let r = route("Hello friends, welcome to the channel. Doston aaj hum samjhenge ki variable kya hota hai. नमस्ते दोस्तों।");
        assert_eq!(r.len(), 3);
        assert_eq!((r[0].lang, r[0].kind), (Lang::En, Kind::English));
        assert_eq!((r[1].lang, r[1].kind), (Lang::Hi, Kind::Hinglish));
        assert_eq!((r[2].lang, r[2].kind), (Lang::Hi, Kind::Hindi));
        assert!(r[1].text.contains("दोस्तों आज हम समझेंगे"));
        assert_eq!(number_to_hindi(2026), "दो हज़ार छब्बीस");
        // Hindi words that the English dictionary also lists must stay Hindi
        assert_eq!(to_devanagari("lambe"), "लंबे");
        assert_eq!(to_devanagari("lag raha hai"), "लग रहा है");
        assert_eq!(to_devanagari("kamra"), "कमरा");
        assert_eq!(roman_hindi_to_deva("samjhenge"), "समझेंगे");
        assert_eq!(roman_hindi_to_deva("chalta"), "चलता");
        assert_eq!(roman_hindi_to_deva("karke"), "करके");
        assert_eq!(roman_hindi_to_deva("pakka"), "पक्का");
        assert_eq!(roman_hindi_to_deva("pyaar"), "प्यार");
        assert_eq!(roman_hindi_to_deva("kitna"), "कितना");        assert_eq!(roman_hindi_to_deva("sampark"), "संपर्क");
        assert_eq!(roman_hindi_to_deva("bandar"), "बंदर");
    }
}
