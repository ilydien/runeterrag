export interface Card {
  cardCode: string;
  name: string;
  cost: number;
  attack: number;
  health: number;
  type: string;
  supertype: string;
  regions: string[];
  keywords: string[];
  subtypes: string[];
  descriptionRaw: string;
  levelupDescriptionRaw: string;
  flavorText: string;
  rarity: string;
  set: string;
  formats: string[];
  collectible: boolean;
  artistName: string;
  associatedCardRefs: string[];
  spellSpeed: string;
}

export interface MetaSet {
  code: string;
  name: string;
}

export interface MetaRegion {
  name: string;
  abbreviation: string;
}

export interface MetaKeyword {
  name: string;
  description: string;
}

export interface CatalogMeta {
  sets: MetaSet[];
  regions: MetaRegion[];
  keywords: MetaKeyword[];
  formats: string[];
  stats: {
    cards: number;
    collectible: number;
    regions: number;
    keywords: number;
    sets: number;
  };
}

export interface Catalog {
  cards: Card[];
  meta: CatalogMeta;
  byCode: Map<string, Card>;
  setNames: Map<string, string>;
  keywordDefs: Map<string, string>;
}

let catalogPromise: Promise<Catalog> | null = null;

export function loadCatalog(): Promise<Catalog> {
  if (!catalogPromise) {
    catalogPromise = Promise.all([
      fetch('/data/cards.json', { headers: { accept: 'application/json' } }),
      fetch('/data/meta.json', { headers: { accept: 'application/json' } }),
    ]).then(async ([cardsResponse, metaResponse]) => {
      if (!cardsResponse.ok) throw new Error(`cards.json returned ${cardsResponse.status}`);
      if (!metaResponse.ok) throw new Error(`meta.json returned ${metaResponse.status}`);

      const cards = (await cardsResponse.json()) as Card[];
      const meta = (await metaResponse.json()) as CatalogMeta;
      const byCode = new Map(cards.map((card) => [card.cardCode, card]));
      const setNames = new Map(meta.sets.map((item) => [item.code, item.name]));
      const keywordDefs = new Map(meta.keywords.map((item) => [item.name.toLowerCase(), item.description]));

      return { cards, meta, byCode, setNames, keywordDefs };
    });
  }
  return catalogPromise;
}

export function imageUrl(cardCode: string): string {
  return `/cards/${encodeURIComponent(cardCode)}.webp`;
}

export function setLabel(catalog: Catalog, code: string): string {
  return catalog.setNames.get(code) || code || 'Unknown set';
}

export function regionLabel(card: Card): string {
  return card.regions.length ? card.regions.join(' · ') : 'Neutral';
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat('id-ID').format(value);
}

export function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function normalize(value: string): string {
  return value
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

export interface AtlasFilters {
  q?: string;
  region?: string;
  set?: string;
  collectible?: boolean;
  keyword?: string;
  type?: string;
  rarity?: string;
  format?: string;
  minCost?: number;
  maxCost?: number;
}

export function filterCards(catalog: Catalog, filters: AtlasFilters): Card[] {
  const query = normalize(filters.q || '');
  const tokens = query.split(' ').filter((token) => token.length > 1);
  const region = filters.region || '';
  const set = filters.set || '';

  return catalog.cards.filter((card) => {
    if (set && card.set !== set) return false;
    if (region === '__neutral' && card.regions.length) return false;
    if (region && region !== '__neutral' && !card.regions.includes(region)) return false;
    if (filters.keyword && !card.keywords.includes(filters.keyword)) return false;
    if (filters.type === 'champion' && card.supertype !== 'Champion') return false;
    if (filters.type === 'follower' && !(card.type === 'Unit' && card.supertype !== 'Champion')) return false;
    if (filters.type === 'unit' && card.type !== 'Unit') return false;
    if (
      filters.type &&
      !['champion', 'follower', 'unit'].includes(filters.type) &&
      card.type.toLowerCase() !== filters.type
    ) {
      return false;
    }
    if (filters.rarity && card.rarity.toLowerCase() !== filters.rarity.toLowerCase()) return false;
    if (filters.format && !card.formats.includes(filters.format)) return false;
    if (filters.minCost !== undefined && card.cost < filters.minCost) return false;
    if (filters.maxCost !== undefined && card.cost > filters.maxCost) return false;
    if (filters.collectible && !card.collectible) return false;
    if (!tokens.length) return true;

    const haystack = normalize(
      [
        card.name,
        card.cardCode,
        card.type,
        card.supertype,
        card.subtypes.join(' '),
        card.regions.join(' '),
        card.keywords.join(' '),
        card.formats.join(' '),
        card.descriptionRaw,
        card.levelupDescriptionRaw,
        card.flavorText,
        setLabel(catalog, card.set),
      ].join(' '),
    );
    return tokens.every((token) => haystack.includes(token));
  });
}

export function cardText(card: Card): string {
  return card.descriptionRaw || card.levelupDescriptionRaw || 'No native card text in this patch.';
}
