# -*- coding: utf-8 -*-
"""Leaf-habit classification of inventory species strings (frozen definition, 2026-10-20).

Classes: 'D' deciduous (leafless in the local dormant season), 'E' evergreen, 'S' semi-deciduous or
brevideciduous / habit depends on climate (excluded from deciduous-evergreen contrasts), 'U' unclassified.
Order of rules: (1) species-level overrides on the Latin binomial, (2) genus of the Latin name,
(3) common names by language with word-boundary matching (French, German, Spanish, Portuguese, English,
Japanese, Chinese). Substring matching of short English words (e.g. 'ash' inside 'washingtonia') is not used.
Habit assignments follow standard dendrology references for street trees; species whose habit varies with
climate (e.g. Fraxinus uhdei, Ulmus parvifolia, Jacaranda mimosifolia, Tipuana tipu, Bischofia javanica) are 'S'.
"""
import re

GENUS_D = set("""platanus fraxinus tilia acer aesculus ginkgo zelkova ulmus celtis populus betula robinia styphnolobium
liquidambar koelreuteria melia carpinus salix gleditsia gleditschia liriodendron catalpa morus cercis lagerstroemia triadica
sapium sapindus firmiana pyrus pirus malus alnus fagus castanea juglans paulownia albizia albizzia delonix bombax ceiba chorisia
taxodium metasequoia larix sorbus crataegus amelanchier parrotia cercidiphyllum nyssa diospyros broussonetia pterocarya corylus
ailanthus gymnocladus cladrastis ostrya phellodendron eucommia toona cotinus hibiscus styrax syringa cornus davidia halesia
prunus magnolia sophora tamarix rhus pistacia cedrela erythrina handroanthus tabebuia terminalia cydonia mespilus aralia
ptelea cercidium parkinsonia euodia tetradium hovenia idesia maclura poncirus elaeagnus hippophae viburnum lonicera
quercus laburnum euonymus rhamnus carya frangula clerodendrum clerodendron chitalpa xchitalpa heptacodium evodia punica
enterolobium chimonanthus vitex ziziphus hamamelis chionanthus philadelphus wisteria caragana lagestroemia gingko parrottia eleagnus
sterculia liquidamber gleditisia koelreutaria cassia_d plumeria""".split())
GENUS_E = set("""ficus cinnamomum ligustrum magnolia_e pinus cedrus cupressus chamaecyparis thuja taxus picea abies pseudotsuga tsuga
sequoia sequoiadendron araucaria podocarpus afrocarpus nageia olea laurus ilex photinia eucalyptus corymbia angophora melaleuca
callistemon lophostemon tristaniopsis waterhousea syzygium acmena cupaniopsis metrosideros pittosporum hymenosporum banksia
grevillea casuarina allocasuarina brachychiton_e schinus eriobotrya arbutus phoenix washingtonia syagrus archontophoenix livistona
roystonea trachycarpus chamaerops butia cordyline yucca dracaena elaeocarpus geijera agonis myoporum olearia lagunaria
pseudopanax corynocarpus dacrycarpus prumnopitys cryptomeria juniperus calocedrus cupressocyparis x_cupressocyparis
camellia osmanthus quercus_e lithocarpus castanopsis michelia magnolia_e2 nerium citrus murraya bauhinia_e cassia_e spathodea
cocos dypsis howea ravenala bucida tabebuia_e callitris buckinghamia harpullia flindersia backhousia glochidion alectryon
heritiera calophyllum garcinia mangifera persea litsea machilus neolitsea schefflera dodonaea tecoma_e trichanthera xylosma
myrsine miconia tibouchina oreopanax pyracantha cotoneaster viburnum_e prunus_e acacia leptospermum kunzea westringia
nothofagus hoheria plagianthus_e sophora_e myrtus luma ceratonia rhamnus_e ligustrum_e phytolacca platycladus libocedrus thuia trachicarpus cycas
psidium ravenea griselinia azara aristotelia agathis maytenus phebalium lophomyrtus pennantia carpodetus dicksonia knightia
vitex_e alectryon alectyron meryta coprosma rhopalostylis harpephyllum stenocarpus castanospermum auranticarpa xanthostemon
schima macaranga aporusa cleistocalyx dimocarpus gordonia aleurites litchi carallia bizmarckia bismarckia brassaia""".split())
GENUS_S = set("""jacaranda tipuana peltophorum caesalpinia libidibia samanea plagianthus brachychiton bischofia sambucus
tecoma koelreuteria_s bougainvillea harpulia""".split())

# species-level overrides on the Latin binomial (first two tokens); value class
SPECIES = {
 'fraxinus uhdei': 'S', 'fraxinus griffithii': 'S', 'ulmus parvifolia': 'S', 'pyrus kawakamii': 'E', 'prunus laurocerasus': 'E',
 'prunus lusitanica': 'E', 'prunus caroliniana': 'E', 'prunus ilicifolia': 'E', 'magnolia grandiflora': 'E', 'magnolia champaca': 'E',
 'magnolia figo': 'E', 'magnolia virginiana': 'S', 'quercus ilex': 'E', 'quercus agrifolia': 'E', 'quercus virginiana': 'E',
 'quercus suber': 'E', 'quercus myrsinifolia': 'E', 'quercus glauca': 'E', 'quercus chrysolepis': 'E', 'quercus wislizeni': 'E',
 'quercus engelmannii': 'E', 'quercus phillyreoides': 'E', 'quercus humboldtii': 'S', 'quercus coccifera': 'E', 'quercus hispanica': 'S',
 'sophora microphylla': 'S', 'sophora tetraptera': 'S', 'sophora x': 'S', 'erythrina crista-galli': 'S', 'handroanthus heptaphyllus': 'S',
 'bauhinia x': 'E', 'bauhinia blakeana': 'E', 'bauhinia variegata': 'D', 'bauhinia forficata': 'D', 'bauhinia purpurea': 'S',
 'cassia fistula': 'D', 'brachychiton acerifolius': 'S', 'brachychiton populneus': 'E', 'brachychiton discolor': 'S',
 'cornus capitata': 'E', 'viburnum tinus': 'E', 'viburnum odoratissimum': 'E', 'ligustrum lucidum': 'E', 'ligustrum japonicum': 'E',
 'pistacia lentiscus': 'E', 'rhus lancea': 'E', 'rhus integrifolia': 'E', 'cotoneaster frigidus': 'S', 'elaeagnus pungens': 'E',
 'elaeagnus x': 'E', 'acacia': 'E', 'tamarix aphylla': 'E', 'hibiscus rosa-sinensis': 'E', 'hibiscus tiliaceus': 'E',
 'koelreuteria elegans': 'S', 'koelreuteria bipinnata': 'S', 'terminalia catappa': 'D', 'terminalia mantaly': 'D',
 'rhamnus alaternus': 'E', 'euonymus japonicus': 'E', 'koelreutaria bipinnata': 'S', 'cassia leptophylla': 'S', 'vitex lucens': 'E',
 'magnolia x': 'D', 'magnolia kobus': 'D', 'magnolia stellata': 'D', 'magnolia liliiflora': 'D', 'magnolia denudata': 'D',
 'prunus avium': 'D', 'prunus serotina': 'D', 'melia azedarach': 'D', 'ceiba speciosa': 'D', 'ceiba pentandra': 'D',
 'sambucus nigra': 'D', 'ficus carica': 'D', 'diospyros kaki': 'D', 'lonicera nitida': 'E', 'tecoma stans': 'S',
}
COMMON = [  # (regex on the lower-cased string, class); word boundaries enforced
 # French
 (r'\bplatane\b|\bmarronnier\b|\btilleul\b|\b[ée]rable\b|\bfr[êe]ne\b|\bmicocoulier\b|\bch[êe]ne\b(?!.*vert)|\borme\b|\bcharme\b'
  r'|\bpeuplier\b|\bpoirier\b|\bcerisier\b|\bf[ée]vier\b|\bsavonnier\b|\brobinier\b|\btulipier\b|\bnoisetier\b|\baulne\b|\bbouleau\b'
  r'|\bsaule\b|\bpommier\b|\bprunier\b|\bnoyer\b|\bailante\b|\bparrotie\b|\bh[êe]tre\b|\bm[ûu]rier\b|\bpaulownia\b|\bsophora\b'
  r'|\bcatalpa\b|\bginkgo\b|\bzelkova\b|\bpterocarya\b|\bcopalme\b|\barbre de jud[ée]e\b|\bliquidambar\b|\bcercidiphyllum\b|\bm[ée]l[èe]ze\b'
  r'|\bsorbier\b|\balisier\b|\bamelanchier\b|\baub[ée]pine\b|\bmagnolia de kobe\b|\bmagnolia de soulange\b|\bplaqueminier\b', 'D'),
 (r'\bch[êe]ne vert\b|\bpin\b|\bc[èe]dre\b|\bif\b|\bsapin\b|\bc[yi]pr[èe]s\b|\bthuya\b|\bhoux\b|\blaurier\b|\bolivier\b|\bs[ée]quoia\b', 'E'),
 # German (parenthesised common names in Vienna)
 (r'ahorn|linde\b|linde\)|eiche\b|eiche\)|esche|ulme|kastanie|birke|pappel|weide|robinie|kirsche|hainbuche|buche\b|buche\)|platane'
  r'|baumhasel|schnurbaum|lederh[üu]lsenbaum|g[öo]tterbaum|z[üu]rgelbaum|walnuss|blasenbaum|mehlbeere|vogelbeere|eberesche|zierapfel'
  r'|zierkirsche|birne|amberbaum|tulpenbaum|lärche|lerche|sumpfzypresse|urweltmammutbaum|trompetenbaum|maulbeer|elsbeere|fl[üu]gelnuss'
  r'|hopfenbuche|zelkove|ginkgo|judasbaum|kuchenbaum|eisenholz|felsenbirne|weissdorn|weißdorn|rotdorn|apfeldorn', 'D'),
 (r'kiefer|f[öo]hre|fichte|tanne|zeder|eibe|thuja|lebensbaum|stechpalme|scheinzypresse', 'E'),
 # Spanish / Portuguese (Bogota, Sao Paulo, Buenos Aires labels)
 (r'\bliquid[áa]mbar\b|\bdurazno\b|\bpl[áa]tano\b|\bpoplar\b|\b[áa]lamo\b|\bmorera\b|\bolmo\b|\bfresno\b(?!.*urap)|\bmanzano\b|\bperal\b'
  r'|\bciruelo\b|\bacer\b|\barce\b|\btilo\b|\bcatalpa\b|\bfalsa acacia\b|\bparaíso\b|\bparaiso\b|\bfresno americano\b|\bginkgo\b'
  r'|\bflamboyan\b|\bflamboyant\b|\bpata de vaca\b|\bpata-de-vaca\b|\bip[êe]\b|\bamora\b|\bseringueira\b(?!x)', 'D'),
 (r'\bsauco\b|\bcerezo\b|\bcapul[íi]\b|\burap[áa]n\b|\baliso\b|\broble\b(?!\s*australiano)|\bsauce\b|\bnogal\b|\bchical[áa]\b|\bsibipiruna\b'
  r'|\btipuana\b|\bjacarand[áa]\b|\bjacaranda\b|\bquaresmeira\b', 'S'),
 (r'\bjazm[íi]n\b|\blaurel\b|\beugenia\b|\bholly\b|\bcipr[ée]s\b|\bpino\b|\bguayac[áa]n de manizales\b|\bcaucho\b|\bcayeno\b|\bhayuelo\b'
  r'|\bpalma\b|\bpalmiche\b|\bfalso pimiento\b|\bacacia\b|\barray[áa]n\b|\bcucharo\b|\bcaballero de la noche\b|\baraucaria\b|\bcorono\b'
  r'|\beucalipto\b|\babutilon\b|\btuno\b|\bcalistemo\b|\bsietecueros\b|\bcajeto\b|\bmano de oso\b|\balcaparro\b|\broble australiano\b'
  r'|\btibar\b|\bescallonia\b|\bchilco\b|\bmangle\b|\bgarrocho\b|\bcedrillo\b|\bguayabo\b|\bgoiaba\b|\bbenjamim\b|\balfeneiro\b|\breseda\b'
  r'|\balecrim\b|\bfalsa murta\b|\bpitanga\b|\bespatodea\b|\bpau ferro\b|\bjeriv[áa]\b|\bareca\b|\bseafortia\b|\baroeira\b|\bpau brasil\b'
  r'|\bmagn[óo]lia amarela\b|\babacate\b|\bligustro\b|\bf[íi]cus\b|\bpalmera\b|\bmimbre\b|\bnn\b(?!\w)', 'E'),
 # English common names (Vancouver, LA County, Christchurch)
 (r'\bmaple\b|\bcherry\b|\bplum\b|\boak\b|\blinden\b|\bhornbeam\b|\bbeech\b|\bash\b|\belm\b|\bbirch\b|\bkatsura\b|\bhorse ?chestnut\b'
  r'|\bcrabapple\b|\bcrab apple\b|\bsnowbell\b|\bhawthorn\b|\bironwood\b|\blilac\b|\bcottonwood\b|\bpoplar\b|\bsweetgum\b|\bsweet gum\b|\bplane\b'
  r'|\bpear\b|\bdogwood\b|\btulip ?tree\b|\blocust\b|\bhoneylocust\b|\bginkgo\b|\bmaidenhair\b|\bredbud\b|\bserviceberry\b|\bzelkova\b'
  r'|\bsumac\b|\bcatalpa\b|\blarch\b|\bdawn redwood\b|\bbald cypress\b|\bwalnut\b|\bchestnut\b|\bwillow\b|\balder\b|\bmulberry\b'
  r'|\bmountain ash\b|\bwhitebeam\b|\bmagnolia (kobus|soulangeana|stellata|loebneri)|\bkobus magnolia\b|\bsaucer magnolia\b|\bstar magnolia\b'
  r'|\btree of heaven\b|\bsilk tree\b|\bmimosa\b|\bsourwood\b|\btupelo\b|\bgolden ?rain\b|\bparrotia\b|\bpersimmon\b|\bhackberry\b'
  r'|\bhop ?hornbeam\b|\bsassafras\b|\bpaulownia\b|\bpagoda tree\b|\bsmoke ?tree\b|\bfringe ?tree\b|\bstewartia\b|\bkentucky coffee\b'
  r'|\byellowwood\b|\bcorktree\b|\bcrape myrtle\b|\bcrapemyrtle\b|\bchinese pistache\b|\bflowering pear\b|\bapple\b|\bhazel\b|\bfilbert\b|\bbasswood\b|\bblackgum\b|\bcoffeetree\b|\bhandkerchief\b|\bchokecherry\b|\bboxelder\b'
  r'|\brose of sharon\b|\bsycamore\b|\bcedrele\b|\bquarante [ée]cus\b|\blilas des indes\b|\bchicot\b|\bmerisier\b|\bam[ée]lanchier\b'
  r'|\bch[âa]taignier\b|\barbre [àa] soie\b|\bcornouiller\b|\bbrevo\b', 'D'),
 (r'\blive oak\b|\bholm oak\b|\bholly oak\b|\bevergreen\b|\bcork oak\b|\bcedar\b|\bfir\b|\bpine\b|\bspruce\b|\bhemlock\b|\bcypress\b'
  r'|\bsequoia\b|\bredwood\b(?<!dawn redwood)|\bholly\b|\barbutus\b|\bstrawberry tree\b|\blaurel\b|\bcamphor\b|\bolive\b|\bpalm\b|\byew\b'
  r'|\bjuniper\b|\bsouthern magnolia\b|\bmagnolia grandiflora\b|\bbottlebrush\b|\beucalyptus\b|\bgum tree\b|\bpepper tree\b|\bcarob\b'
  r'|\bprivet\b|\bphotinia\b|\bloquat\b|\bbrisbane box\b|\btristania\b|\bcarrotwood\b|\bficus\b|\bfig\b|\bbanksia\b|\bpittosporum\b'
  r'|\bkaraka\b|\btotara\b|\bkahikatea\b|\bpohutukawa\b|\bcabbage tree\b|\bmatai\b|\brimu\b|\blancewood\b|\bkowhai\b(?!x)|\baustralian willow\b'
  r'|\bmonkey puzzle\b|\bdeodar\b|\bsilk oak\b|\bwattle\b|\bacacia\b|\bmyrtle\b(?<!crape myrtle)|\bleylandii\b|\barborvitae\b|\bthuja\b|\bfalsecypress\b|\bcalifornia pepper\b|\btro[eè]ne\b|\bpalmier\b|\bmagnolio\b|\bfucsia\b'
  r'|\bsalvio\b|\bnaranjo\b|\braque\b|\bfeijoa\b|\bduraznillo\b|\bchiripique\b|\bpajarito\b', 'E'),
 (r'\bpink trumpet\b|\bcedro andino\b', 'S'),
]
# Japanese street-tree names (Tokyo prefectural roads)
JA = {
 'イチョウ': 'D', 'ハナミズキ': 'D', 'トキワマンサク': 'E', 'トウカエデ': 'D', 'ケヤキ': 'D', 'サクラ': 'D', 'クスノキ': 'E', 'キンモクセイ': 'E',
 'スズカケノキ': 'D', 'プラタナス': 'D', 'マテバシイ': 'E', 'ムクゲ': 'D', 'ヤマモモ': 'E', 'ハナカイドウ': 'D', 'サルスベリ': 'D', 'ハナズオウ': 'D',
 'モッコク': 'E', 'コブシ': 'D', 'サザンカ': 'E', 'ツバキ': 'E', 'ソヨゴ': 'E', 'ウバメガシ': 'E', 'クロガネモチ': 'E', 'マサキ': 'E',
 'ホルトノキ': 'E', 'カツラ': 'D', 'イヌツゲ': 'E', 'ユリノキ': 'D', 'アオギリ': 'D', 'カラタネオガタマ': 'E', 'ヤマボウシ': 'D',
 'モミジバフウ': 'D', 'アメリカフウ': 'D', 'シラカシ': 'E', 'エンジュ': 'D', 'ハナモモ': 'D', 'ヒイラギモクセイ': 'E', 'ドウダンツツジ': 'D',
 'ライラック': 'D', 'ロウバイ': 'D', 'シャリンバイ': 'E', 'ジョウリョクヤマボウシ': 'E', 'ガマズミ': 'D', 'フウ': 'D', 'マンサク': 'D',
 'ナンキンハゼ': 'D', 'トチノキ': 'D', 'ニセアカシア': 'D', 'シダレヤナギ': 'D', 'ヤナギ': 'D', 'ポプラ': 'D', 'イロハモミジ': 'D',
 'ハクモクレン': 'D', 'モクレン': 'D', 'ボダイジュ': 'D', 'アキニレ': 'S', 'ニレ': 'D', 'ヒメシャラ': 'D', 'ナツツバキ': 'D', 'エゴノキ': 'D',
 'ウメ': 'D', 'カナメモチ': 'E', 'ベニカナメモチ': 'E', 'タイサンボク': 'E', 'ヒマラヤスギ': 'E', 'クロマツ': 'E', 'アカマツ': 'E',
 'ゲッケイジュ': 'E', 'オリーブ': 'E', 'ヤブツバキ': 'E', 'アラカシ': 'E', 'スダジイ': 'E', 'タブノキ': 'E', 'ネズミモチ': 'E',
 'トウネズミモチ': 'E', 'ヒイラギ': 'E', 'カイヅカイブキ': 'E', 'サンゴジュ': 'E', 'ユズリハ': 'E', 'イスノキ': 'E', 'ヤツデ': 'E',
 'ヤブニッケイ': 'E', 'シマトネリコ': 'E', 'メタセコイア': 'D', 'ラクウショウ': 'D', 'ハナノキ': 'D', 'ハルニレ': 'D', 'コナラ': 'D',
 'クヌギ': 'D', 'ムクノキ': 'D', 'エノキ': 'D', 'センダン': 'D', 'キリ': 'D', 'ネムノキ': 'D', 'ザクロ': 'D', 'カキ': 'D', 'ヤマザクラ': 'D',
 'ソメイヨシノ': 'D', 'ジャカランダ': 'S', 'デイゴ': 'D', 'ヤマボウシ（常緑）': 'E', 'ツゲ': 'E', 'ホウキモモ': 'D', 'ナンテン': 'E', 'サンシュユ': 'D', 'シャクナゲ': 'E', 'カクレミノ': 'E',
 'モチノキ': 'E', 'トサミズキ': 'D', 'アジサイ': 'D', 'ニオイヒバ': 'E', 'フェイジョア': 'E', 'ベニバナトチノキ': 'D', 'セイヨウトチノキ': 'D',
 'シナノキ': 'D', 'ナナカマド': 'D', 'ヒトツバタゴ': 'D', 'ハナノキ（ハナカエデ）': 'D', 'ヒメリンゴ': 'D', 'オオシマザクラ': 'D',
}
# Chinese names (Taipei, Taichung)
ZH = {
 '榕樹': 'E', '茄苳': 'S', '茄冬': 'S', '樟樹': 'E', '楓香': 'D', '臺灣欒樹': 'D', '台灣欒樹': 'D', '白千層': 'E', '黑板樹': 'E', '小葉欖仁': 'D',
 '小葉欖仁樹': 'D', '大花紫薇': 'D', '水黃皮': 'S', '大王椰子': 'E', '光蠟樹': 'S', '木棉': 'D', '苦楝': 'D', '菩提樹': 'S', '山櫻花': 'D',
 '紫薇': 'D', '盾柱木': 'S', '烏桕': 'D', '烏臼': 'D', '阿勃勒': 'D', '蒲葵': 'E', '榔榆': 'S', '九芎': 'D', '芒果': 'E', '櫸': 'D', '臺灣櫸': 'D',
 '台灣櫸': 'D', '福木': 'E', '垂榕': 'E', '黃連木': 'D', '蘭嶼羅漢松': 'E', '印度紫檀': 'S', '黃脈刺桐': 'S', '洋紅風鈴木': 'D', '羅漢松': 'E',
 '美人樹': 'D', '欖仁樹': 'D', '欖仁': 'D', '羅比親王海棗': 'E', '富士櫻': 'D', '印度橡膠樹': 'E', '肯氏蒲桃': 'E', '黃椰子': 'E', '火焰木': 'E',
 '杜英': 'E', '風鈴木': 'D', '鐵刀木': 'E', '青楓': 'D', '豔紫荊': 'E', '艷紫荊': 'E', '鳳凰木': 'D', '大葉山欖': 'E', '猢猻木': 'D', '水柳': 'D',
 '落羽杉': 'D', '鐵冬青': 'E', '桃花心木': 'S', '龍柏': 'E', '流蘇': 'D', '血桐': 'E', '構樹': 'D', '無患子': 'D', '馬拉巴栗': 'E', '蘭嶼烏心石': 'E',
 '櫻花': 'D', '樟': 'E', '掌葉蘋婆': 'D', '黃金風鈴木': 'D', '瓊崖海棠': 'E', '青剛櫟': 'E', '棍棒椰子': 'E', '象牙木': 'E', '桑樹': 'D', '刺桐': 'D',
 '緬梔': 'D', '雞蛋花': 'D', '烏?': 'D', '台灣海棗': 'E', '亞歷山大椰子': 'E', '印度黃檀': 'D', '樹蘭': 'E', '月橘': 'E', '七里香': 'E',
 '欖李': 'E', '白水木': 'E', '海檬果': 'E', '大葉桃花心木': 'S', '大葉欖仁': 'D', '楝': 'D', '銀樺': 'E', '小葉南洋杉': 'E', '南洋杉': 'E',
 '琉球松': 'E', '黑松': 'E', '木麻黃': 'E', '相思樹': 'E', '台灣肖楠': 'E', '臺灣肖楠': 'E', '鐵樹': 'E', '茶花': 'E', '桂花': 'E', '仙丹花': 'E',
 '黃槿': 'E', '烏心石': 'E', '雀榕': 'S', '龍眼': 'E', '大葉桉': 'E', '陰香': 'E', '蓮霧': 'E', '白玉蘭': 'E', '錫蘭橄欖': 'E',
 '大葉楠': 'E', '朴樹': 'D', '羊蹄甲': 'S', '第倫桃': 'E', '梅花': 'D', '柳': 'D', '竹柏': 'E', '酒瓶椰子': 'E', '壯幹棕櫚': 'E', '落羽松': 'D', '雨豆樹': 'S', '欒樹': 'D', '槭': 'D', '楓': 'D', '梅': 'D', '桃': 'D', '李': 'D',
}

def genus_species(s):
    s = re.sub(r"[\"'“”‘’].*?[\"'“”‘’]", ' ', s)          # drop cultivar names
    s = re.sub(r'\(.*?\)', ' ', s)
    tok = [t for t in re.split(r'[\s,]+', s) if t]
    if not tok:
        return '', ''
    g = tok[0]
    sp = tok[1] if len(tok) > 1 else ''
    if sp == 'x' and len(tok) > 2:
        sp = 'x'
    return g, sp

def classify(raw):
    if raw is None:
        return 'U'
    s = str(raw).strip()
    if not s or s.lower() in ('nan', 'none'):
        return 'U'
    if re.search(r'[぀-ヿ]', s):                 # Japanese kana
        for k in sorted(JA, key=len, reverse=True):
            if k in s:
                return JA[k]
        return 'U'
    if re.search(r'[一-鿿]', s):                 # Chinese
        if s in ZH:
            return ZH[s]
        for k in sorted(ZH, key=len, reverse=True):
            if len(k) >= 2 and k in s:
                return ZH[k]
        return 'U'
    low = s.lower()
    g, sp = genus_species(low)
    bi = f'{g} {sp}'.strip()
    for k, v in SPECIES.items():
        if bi == k or (k.endswith(' x') and bi == k) or (' ' not in k and g == k):
            return v
    if g in GENUS_S:
        return 'S'
    if g in GENUS_D:
        return 'D'
    if g in GENUS_E:
        return 'E'
    # Sao Paulo strings are '<common> <epithet>': check epithet-free common rules below
    for pat, cls in COMMON:
        if re.search(pat, low):
            # evergreen exceptions written as separate E patterns must win when both match
            for pat2, cls2 in COMMON:
                if cls2 == 'E' and re.search(pat2, low) and cls != 'E':
                    if re.search(r'live oak|holm oak|holly oak|cork oak|evergreen|southern magnolia|australian willow|roble australiano|silk oak|ch[êe]ne vert', low):
                        return 'E'
            return cls
    return 'U'

if __name__ == '__main__':
    for t in ['washingtonia robusta', 'fraxinus pennsylvanica', 'live oak', 'coast live oak', 'flowering ash', 'ジョウリョクヤマボウシ',
              'ヤマボウシ', 'abutilon blanco', 'australian willow', 'roble australiano', 'roble', 'quercus agrifolia', 'chêne', 'chêne vert',
              'acer platanoides (spitzahorn)', 'tilia cordata (winterlinde)', 'pinus nigra (schwarzkiefer)', 'magnolia grandiflora',
              'kobus magnolia', 'southern magnolia', 'western red cedar', 'kwanzan flowering cherry', '臺灣欒樹', '茄苳', 'sauco',
              'sibipiruna peltophoroides', 'ipê amarelo chrysotricha', 'flindersia australis', 'pirus calleryana chanticleer', 'hibiscus syriacus']:
        print(f'{t:40s} {classify(t)}')
