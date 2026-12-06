"""One spelling per lyrics language: ``eng``, ``jpn`` and ``jp`` become ``en`` and ``ja``.

Embedded lyrics kept Navidrome's ISO 639-2 ``lang`` tag while detection wrote ISO 639-1, and people
typed country codes, so one language showed up as several browse filters. The mapping is a frozen
copy of ``core.lyrics.language_codes`` at this revision; new writes go through that module.
"""

from alembic import op

revision = "0068_language_codes"
down_revision = "0067_track_resync_requests"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TEMPORARY TABLE language_code_map (code text PRIMARY KEY, canonical text NOT NULL)
            ON COMMIT DROP;
        INSERT INTO language_code_map VALUES
            ('aar','aa'), ('abk','ab'), ('afr','af'), ('aka','ak'), ('alb','sq'), ('amh','am'), ('ara','ar'),
            ('arabic','ar'), ('arb','ar'), ('arg','an'), ('arm','hy'), ('asm','as'), ('ava','av'), ('ave','ae'),
            ('aym','ay'), ('aze','az'), ('bak','ba'), ('bam','bm'), ('baq','eu'), ('bel','be'), ('ben','bn'),
            ('bis','bi'), ('bod','bo'), ('bos','bs'), ('bre','br'), ('bul','bg'), ('bur','my'), ('cantonese','yue'),
            ('cat','ca'), ('ces','cs'), ('cha','ch'), ('che','ce'), ('chi','zh'), ('chinese','zh'), ('chu','cu'),
            ('chv','cv'), ('cmn','zh'), ('cn','zh'), ('cor','kw'), ('cos','co'), ('cre','cr'), ('cym','cy'),
            ('cz','cs'), ('cze','cs'), ('dan','da'), ('deu','de'), ('div','dv'), ('dk','da'), ('dut','nl'),
            ('dzo','dz'), ('ell','el'), ('eng','en'), ('english','en'), ('epo','eo'), ('est','et'), ('eus','eu'),
            ('ewe','ee'), ('fao','fo'), ('fas','fa'), ('fij','fj'), ('filipino','fil'), ('fin','fi'), ('fra','fr'),
            ('fre','fr'), ('french','fr'), ('fry','fy'), ('ful','ff'), ('geo','ka'), ('ger','de'), ('german','de'),
            ('gla','gd'), ('gle','ga'), ('glg','gl'), ('glv','gv'), ('gr','el'), ('gre','el'), ('grn','gn'),
            ('guj','gu'), ('hat','ht'), ('hau','ha'), ('heb','he'), ('her','hz'), ('hin','hi'), ('hindi','hi'),
            ('hmo','ho'), ('hrv','hr'), ('hun','hu'), ('hye','hy'), ('ibo','ig'), ('ice','is'), ('ido','io'),
            ('iii','ii'), ('iku','iu'), ('ile','ie'), ('in','id'), ('ina','ia'), ('ind','id'), ('indonesian','id'),
            ('ipk','ik'), ('isl','is'), ('ita','it'), ('italian','it'), ('iw','he'), ('japanese','ja'), ('jav','jv'),
            ('ji','yi'), ('jp','ja'), ('jpn','ja'), ('jw','jv'), ('kal','kl'), ('kan','kn'), ('kas','ks'),
            ('kat','ka'), ('kau','kr'), ('kaz','kk'), ('khm','km'), ('kik','ki'), ('kin','rw'), ('kir','ky'),
            ('kom','kv'), ('kon','kg'), ('kor','ko'), ('korean','ko'), ('kr','ko'), ('kua','kj'), ('kur','ku'),
            ('lao','lo'), ('lat','la'), ('lav','lv'), ('lim','li'), ('lin','ln'), ('lit','lt'), ('ltz','lb'),
            ('lub','lu'), ('lug','lg'), ('mac','mk'), ('mah','mh'), ('mal','ml'), ('mandarin','zh'), ('mao','mi'),
            ('mar','mr'), ('may','ms'), ('mkd','mk'), ('mlg','mg'), ('mlt','mt'), ('mo','ro'), ('mon','mn'),
            ('mri','mi'), ('msa','ms'), ('mya','my'), ('nau','na'), ('nav','nv'), ('nbl','nr'), ('nde','nd'),
            ('ndo','ng'), ('nep','ne'), ('nld','nl'), ('nno','nn'), ('nob','nb'), ('nor','no'), ('nya','ny'),
            ('oci','oc'), ('oji','oj'), ('ori','or'), ('orm','om'), ('oss','os'), ('pan','pa'), ('per','fa'),
            ('pes','fa'), ('pli','pi'), ('pol','pl'), ('por','pt'), ('portuguese','pt'), ('punjabi','pa'), ('pus','ps'),
            ('que','qu'), ('roh','rm'), ('ron','ro'), ('rum','ro'), ('run','rn'), ('rus','ru'), ('russian','ru'),
            ('sag','sg'), ('san','sa'), ('sin','si'), ('slk','sk'), ('slo','sk'), ('slv','sl'), ('sme','se'),
            ('smo','sm'), ('sna','sn'), ('snd','sd'), ('som','so'), ('sot','st'), ('spa','es'), ('spanish','es'),
            ('sqi','sq'), ('srd','sc'), ('srp','sr'), ('ssw','ss'), ('sun','su'), ('swa','sw'), ('swe','sv'),
            ('tagalog','tl'), ('tah','ty'), ('tam','ta'), ('tat','tt'), ('tel','te'), ('tgk','tg'), ('tgl','tl'),
            ('tha','th'), ('thai','th'), ('tib','bo'), ('tir','ti'), ('ton','to'), ('tsn','tn'), ('tso','ts'),
            ('tuk','tk'), ('tur','tr'), ('turkish','tr'), ('twi','tw'), ('ua','uk'), ('uig','ug'), ('ukr','uk'),
            ('urd','ur'), ('urdu','ur'), ('uzb','uz'), ('ven','ve'), ('vie','vi'), ('vietnamese','vi'), ('vn','vi'),
            ('vol','vo'), ('wel','cy'), ('wln','wa'), ('wol','wo'), ('xho','xh'), ('yid','yi'), ('yor','yo'),
            ('zha','za'), ('zho','zh'), ('zsm','ms'), ('zul','zu');
        CREATE FUNCTION pg_temp.canonical_language(value text) RETURNS text
        LANGUAGE sql STABLE AS $$
            SELECT CASE
                WHEN whole = '' THEN NULL
                WHEN whole IN (SELECT code FROM language_code_map)
                    AND length(whole) > 3 THEN (SELECT canonical FROM language_code_map WHERE code = whole)
                WHEN base IN ('mis', 'mul', 'n/a', 'none', 'null', 'und', 'unknown', 'xxx', 'zxx') OR base !~ '^[a-z]{2,3}$' THEN NULL
                ELSE coalesce((SELECT canonical FROM language_code_map WHERE code = base), base)
            END
            FROM (SELECT lower(btrim(value)) AS whole,
                         split_part(replace(lower(btrim(value)), '_', '-'), '-', 1) AS base) cleaned
        $$;
        UPDATE lyrics SET language = pg_temp.canonical_language(language)
        WHERE language IS DISTINCT FROM pg_temp.canonical_language(language);
        -- Curations rank by the detected distribution: merge the shares of codes that fold together.
        -- provenance.languages is detection's record: {languages: {code: share}, primary_language}.
        UPDATE lyrics SET provenance = jsonb_set(provenance, '{languages,languages}', (
            SELECT coalesce(jsonb_object_agg(code, share), '{}'::jsonb) FROM (
                SELECT pg_temp.canonical_language(entry.key) AS code,
                       sum((entry.value)::double precision) AS share
                FROM jsonb_each(provenance#>'{languages,languages}') entry
                WHERE jsonb_typeof(entry.value) = 'number'
                  AND pg_temp.canonical_language(entry.key) IS NOT NULL
                GROUP BY 1
            ) merged
        ))
        WHERE jsonb_typeof(provenance#>'{languages,languages}') = 'object' AND EXISTS (
            SELECT 1 FROM jsonb_object_keys(provenance#>'{languages,languages}') key
            WHERE pg_temp.canonical_language(key) IS DISTINCT FROM key
        );
        UPDATE lyrics SET provenance = jsonb_set(provenance, '{languages,primary_language}',
            coalesce(to_jsonb(pg_temp.canonical_language(provenance#>>'{languages,primary_language}')),
                     'null'::jsonb))
        WHERE jsonb_typeof(provenance#>'{languages,primary_language}') = 'string'
          AND pg_temp.canonical_language(provenance#>>'{languages,primary_language}')
              IS DISTINCT FROM provenance#>>'{languages,primary_language}';
        DROP FUNCTION pg_temp.canonical_language(text);
    """)


def downgrade():
    # The original spellings are not kept; the canonical codes are valid for every reader.
    pass
