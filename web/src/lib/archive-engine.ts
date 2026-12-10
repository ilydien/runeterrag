import {
  type Card,
  type Catalog,
  formatNumber,
  normalize,
  regionLabel,
  setLabel,
} from './catalog';

export type ArchiveAnswerKind = 'keyword' | 'cards' | 'aggregate' | 'error';

export interface AnswerBlock {
  type: 'paragraph' | 'heading' | 'kv' | 'text' | 'bullets';
  text?: string;
  title?: string;
  items?: string[] | Array<{ label: string; value: string | number }>;
}

export interface ArchiveAnswer {
  kind: ArchiveAnswerKind;
  title: string;
  summary: string;
  cards: Card[];
  total: number;
  query: string;
  atlasQuery?: string;
  focus?: Card;
  keyword?: { name: string; description: string };
  rows?: { key: string; count: number }[];
  filterRegion?: string;
  filterKeyword?: string;
  filterType?: string;
  filterMaxCost?: number;
  blocks?: AnswerBlock[];
  source?: 'api' | 'local';
  retrievalMode?: string;
  responseStatus?: 'normal' | 'refusal' | 'fallback';
}

const STOPWORDS = new Set([
  'apa',
  'itu',
  'yang',
  'dan',
  'dengan',
  'untuk',
  'dari',
  'kartu',
  'card',
  'cards',
  'the',
  'a',
  'an',
  'is',
  'are',
  'what',
  'which',
  'that',
  'with',
  'and',
  'or',
  'to',
  'of',
  'in',
  'on',
  'by',
  'per',
  'cost',
  'mana',
  'level',
  'lvl',
  'region',
  'wilayah',
  'sebaran',
  'distribution',
  'semua',
  'all',
  'list',
  'tampilkan',
  'show',
  'me',
  'my',
]);

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function containsPhrase(haystack: string, phrase: string): boolean {
  const needle = normalize(phrase);
  if (!needle) return false;
  return new RegExp(`(^|[^a-z0-9])${escapeRegExp(needle)}([^a-z0-9]|$)`, 'i').test(haystack);
}

function compareCards(a: Card, b: Card): number {
  if (a.collectible !== b.collectible) return a.collectible ? -1 : 1;
  return a.name.localeCompare(b.name) || a.cardCode.localeCompare(b.cardCode);
}

function uniqueCards(cards: Card[]): Card[] {
  const seen = new Set<string>();
  return cards.filter((card) => {
    if (seen.has(card.cardCode)) return false;
    seen.add(card.cardCode);
    return true;
  });
}

function parseMaxCost(query: string): number | null {
  const patterns = [
    /(?:cost|mana)\s*(?:<=|≤|<|max|maks|maksimal)?\s*(\d+)/i,
    /(\d+)\s*(?:mana|cost)/i,
  ];
  for (const pattern of patterns) {
    const match = query.match(pattern);
    if (match) return Number(match[1]);
  }
  return null;
}

function parseType(query: string): string | null {
  if (/\bchampion\b/.test(query)) return 'champion';
  for (const type of ['unit', 'spell', 'landmark', 'equipment', 'ability']) {
    if (new RegExp(`\\b${type}\\b`).test(query)) return type;
  }
  return null;
}

function cardMatchesRegion(card: Card, region: string): boolean {
  return card.regions.includes(region);
}

function filterByContext(
  catalog: Catalog,
  options: { region?: string; keyword?: string; type?: string | null; maxCost?: number | null },
): Card[] {
  return catalog.cards
    .filter((card) => {
      if (options.region && !cardMatchesRegion(card, options.region)) return false;
      if (options.keyword && !card.keywords.includes(options.keyword)) return false;
      if (options.type && options.type !== 'champion' && card.type.toLowerCase() !== options.type) return false;
      if (options.type === 'champion' && card.supertype !== 'Champion') return false;
      if (options.maxCost !== null && options.maxCost !== undefined && card.cost > options.maxCost) return false;
      return true;
    })
    .sort(compareCards);
}

function textSearch(catalog: Catalog, query: string): Card[] {
  const terms = query
    .split(' ')
    .filter((term) => term.length > 1 && !STOPWORDS.has(term));
  if (!terms.length) return [];

  return catalog.cards
    .map((card) => {
      const name = normalize(card.name);
      const code = normalize(card.cardCode);
      const description = normalize(`${card.descriptionRaw} ${card.levelupDescriptionRaw}`);
      const keywords = card.keywords.map(normalize);
      const regions = card.regions.map(normalize);
      const set = normalize(setLabel(catalog, card.set));
      let score = 0;

      if (name === query) score += 200;
      else if (name.includes(query)) score += 100;
      if (code === query) score += 200;
      if (description.includes(query)) score += 40;
      if (keywords.some((keyword) => keyword === query)) score += 80;

      for (const term of terms) {
        if (name.includes(term)) score += 20;
        if (keywords.some((keyword) => keyword.includes(term))) score += 12;
        if (description.includes(term)) score += 4;
        if (regions.some((region) => region.includes(term))) score += 8;
        if (set.includes(term)) score += 2;
      }

      if (card.collectible) score += 1;
      return { card, score };
    })
    .filter((entry) => entry.score >= 8)
    .sort((a, b) => b.score - a.score || compareCards(a.card, b.card))
    .map((entry) => entry.card);
}

function findCardGroup(catalog: Catalog, query: string): Card[] {
  const matches = catalog.cards.filter((card) => {
    const name = normalize(card.name);
    return name.length >= 3 && containsPhrase(query, card.name);
  });
  if (!matches.length) return [];

  const names = new Set(matches.map((card) => normalize(card.name)));
  if (names.size !== 1) {
    const exact = matches.filter((card) => normalize(card.name) === query);
    return exact.length ? exact : matches;
  }
  return matches;
}

function regionRows(catalog: Catalog): { key: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const card of catalog.cards) {
    if (!card.regions.length) {
      counts.set('Neutral', (counts.get('Neutral') || 0) + 1);
      continue;
    }
    for (const region of card.regions) {
      counts.set(region, (counts.get(region) || 0) + 1);
    }
  }
  return [...counts.entries()]
    .map(([key, count]) => ({ key, count }))
    .sort((a, b) => b.count - a.count || a.key.localeCompare(b.key));
}

function errorAnswer(query: string): ArchiveAnswer {
  return {
    kind: 'error',
    title: 'Tidak ditemukan',
    summary: `Tidak ada kartu yang cocok dengan “${query}”. Coba nama kartu, keyword, region, atau frasa yang lebih sederhana.`,
    cards: [],
    total: 0,
    query,
  };
}

export function answerQuery(catalog: Catalog, rawQuery: string): ArchiveAnswer {
  const query = rawQuery.trim();
  const q = normalize(query);
  if (!q) return errorAnswer(query);

  if (/(sebaran|distribusi|distribution|per region|by region)/.test(q)) {
    const rows = regionRows(catalog);
    return {
      kind: 'aggregate',
      title: 'Kartu per region',
      summary: `${formatNumber(catalog.cards.length)} kartu tersebar di ${rows.length} region.`,
      cards: [],
      total: catalog.cards.length,
      rows,
      query,
    };
  }

  const regionHit = [...catalog.meta.regions]
    .sort((a, b) => b.name.length - a.name.length)
    .find((region) => containsPhrase(q, region.name));
  const keywordHit = [...catalog.meta.keywords]
    .sort((a, b) => b.name.length - a.name.length)
    .find((keyword) => containsPhrase(q, keyword.name));
  const type = parseType(q);
  const maxCost = parseMaxCost(q);
  const createIntent = /(membuat|create|creates|summon|memanggil|menyebut|mention|hasilkan)/.test(q);

  if (createIntent) {
    const phrase = q
      .replace(/\b(kartu|card|cards|yang|that|membuat|create|creates|summon|memanggil|menyebut|mention|hasilkan)\b/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (phrase.length >= 3) {
      const matches = catalog.cards
        .filter((card) => normalize(`${card.descriptionRaw} ${card.levelupDescriptionRaw}`).includes(phrase))
        .sort(compareCards);
      if (matches.length) {
        const cards = matches.slice(0, 12);
        const displayPhrase = phrase.replace(/\b[a-z]/g, (character) => character.toUpperCase());
        return {
          kind: 'cards',
          title: `Kartu yang menyebut “${displayPhrase}”`,
          summary: `${formatNumber(matches.length)} kartu menyebut “${displayPhrase}” di teks kartunya.`,
          cards,
          total: matches.length,
          query,
          atlasQuery: phrase,
          focus: cards[0],
        };
      }
    }
  }

  const cardGroup = findCardGroup(catalog, q);
  if (cardGroup.length) {
    const wantsLevelTwo = /(level\s*2|lvl\s*2)/.test(q);
    const sameName = cardGroup.filter((card) => normalize(card.name) === normalize(cardGroup[0].name));
    const focus = wantsLevelTwo
      ? sameName.find((card) => !card.collectible && card.type === 'Unit') || sameName[0]
      : sameName.find((card) => card.collectible) || sameName[0];

    const relatedCodes = new Set<string>(focus.associatedCardRefs);
    for (const card of sameName) relatedCodes.add(card.cardCode);
    const related = uniqueCards([
      focus,
      ...[...relatedCodes]
        .map((code) => catalog.byCode.get(code))
        .filter((card): card is Card => Boolean(card)),
    ]);

    const stat =
      focus.type === 'Unit'
        ? `${focus.attack}/${focus.health}`
        : `${focus.type}${focus.spellSpeed ? ` · ${focus.spellSpeed}` : ''}`;

    return {
      kind: 'cards',
      title: wantsLevelTwo ? `${focus.name} · level 2` : focus.name,
      summary: `${focus.name} · ${focus.cost} cost · ${stat} · ${regionLabel(focus)}. ${formatNumber(
        related.length,
      )} related cards.`,
      cards: related.length ? related : [focus],
      focus,
      total: related.length || 1,
      query,
      atlasQuery: focus.name,
    };
  }

  if (keywordHit) {
    const cards = filterByContext(catalog, {
      region: regionHit?.name,
      keyword: keywordHit.name,
      type,
      maxCost,
    });
    const context = [
      regionHit?.name,
      keywordHit.name,
      type && type !== 'champion' ? type : type === 'champion' ? 'champion' : '',
      maxCost !== null ? `cost ≤ ${maxCost}` : '',
    ].filter(Boolean);
    return {
      kind: 'keyword',
      title: context.join(' · '),
      summary: `${formatNumber(cards.length)} kartu cocok. ${keywordHit.description}`,
      keyword: keywordHit,
      cards: cards.slice(0, 12),
      total: cards.length,
      query,
      filterRegion: regionHit?.name,
      filterKeyword: keywordHit.name,
      filterType: type || undefined,
      filterMaxCost: maxCost ?? undefined,
    };
  }

  if (regionHit || type || maxCost !== null) {
    const cards = filterByContext(catalog, {
      region: regionHit?.name,
      keyword: keywordHit?.name,
      type,
      maxCost,
    });
    const title = [
      regionHit?.name,
      type && type !== 'champion' ? type : type === 'champion' ? 'champion' : '',
      maxCost !== null ? `cost ≤ ${maxCost}` : '',
    ]
      .filter(Boolean)
      .join(' · ');
    return {
      kind: 'cards',
      title: title || 'Kartu terfilter',
      summary: `${formatNumber(cards.length)} kartu cocok dengan filter ini.`,
      cards: cards.slice(0, 12),
      total: cards.length,
      query,
      filterRegion: regionHit?.name,
      filterType: type || undefined,
      filterMaxCost: maxCost ?? undefined,
    };
  }

  const matches = textSearch(catalog, q);
  if (matches.length) {
    return {
      kind: 'cards',
      title: `Hasil untuk “${query}”`,
      summary: `${formatNumber(matches.length)} kartu cocok dengan pencarian ini.`,
      cards: matches.slice(0, 12),
      total: matches.length,
      query,
      atlasQuery: query,
      focus: matches[0],
    };
  }

  return errorAnswer(query);
}
