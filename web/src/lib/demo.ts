export interface DemoCard {
  cardCode: string;
  name: string;
  cost: number;
  attack: number;
  health: number;
  type: string;
  supertype?: string;
  regions: string[];
  keywords: string[];
  descriptionRaw: string;
  rarity?: string;
  collectible?: boolean;
  textStatus?: string;
}

export type DemoAnswer =
  | {
      kind: 'keyword';
      keyword: { name: string; description: string };
      cardCount: number;
      cards: DemoCard[];
    }
  | { kind: 'cards'; title: string; cards: DemoCard[]; note?: string }
  | { kind: 'aggregate'; title: string; rows: { key: string; count: number }[] }
  | {
      kind: 'mentions';
      title: string;
      mentions: { card: DemoCard; spans: string[] }[];
    }
  | { kind: 'error'; message: string };

export const demoStats = {
  cards: 2512,
  edges: 21403,
  regions: 11,
  keywords: 64,
  collectible: 1647,
  textless: 183,
};

export const demoRegions = [
  { key: 'Shurima', count: 287 },
  { key: 'Bandle City', count: 269 },
  { key: 'Ionia', count: 266 },
  { key: 'Piltover & Zaun', count: 255 },
  { key: 'Targon', count: 254 },
  { key: 'Bilgewater', count: 241 },
  { key: 'Shadow Isles', count: 241 },
  { key: 'Freljord', count: 235 },
  { key: 'Noxus', count: 234 },
  { key: 'Demacia', count: 223 },
  { key: 'Runeterra', count: 97 },
];

export const demoKeywords = [
  { key: 'Burst', count: 331 },
  { key: 'Slow', count: 329 },
  { key: 'Fast', count: 183 },
  { key: 'Landmark', count: 129 },
  { key: 'Skill', count: 115 },
  { key: 'Overwhelm', count: 114 },
  { key: 'Focus', count: 99 },
  { key: 'Quick Attack', count: 91 },
  { key: 'Fearsome', count: 88 },
  { key: 'Elusive', count: 81 },
  { key: 'Challenger', count: 77 },
  { key: 'Tough', count: 71 },
];

export const demoMeta = {
  regions: demoRegions.map((row) => ({ name: row.key })),
  keywords: [
    { name: 'Fearsome', description: 'Can only be blocked by enemies with 3 or more Power.' },
    { name: 'Elusive', description: 'Can only be blocked by other Elusive units.' },
    { name: 'Deep', description: 'When your deck has 15 or fewer cards, you are Deep.' },
    { name: 'Evolve', description: 'I have +2|+2 once you have played units with 6+ unique positive keywords.' },
    { name: 'Quick Attack', description: 'While attacking, strikes before its blocker.' },
    { name: 'Overwhelm', description: 'Inflicts damage beyond what would kill the target to the enemy Nexus.' },
    { name: 'Challenger', description: 'Can choose which enemy unit blocks.' },
    { name: 'Tough', description: 'Takes 1 less damage from all sources.' },
  ],
};

const yasuo: DemoCard = {
  cardCode: '01IO015',
  name: 'Yasuo',
  cost: 4,
  attack: 4,
  health: 4,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Ionia'],
  keywords: ['Quick Attack'],
  descriptionRaw: 'When you Stun or Recall an enemy, I deal 2 to it.',
  rarity: 'Champion',
  collectible: true,
  textStatus: 'native',
};

const yasuoL2: DemoCard = {
  cardCode: '01IO015T1',
  name: 'Yasuo',
  cost: 4,
  attack: 5,
  health: 5,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Ionia'],
  keywords: ['Quick Attack'],
  descriptionRaw: 'When you Stun or Recall an enemy, I strike it.',
  rarity: 'Champion',
  collectible: false,
  textStatus: 'native',
};

const lux: DemoCard = {
  cardCode: '01DE042T2',
  name: 'Lux',
  cost: 5,
  attack: 4,
  health: 6,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Demacia'],
  keywords: ['Barrier'],
  descriptionRaw: 'Each time you play 6+ mana of spells, create a Final Spark in hand.',
  rarity: 'Champion',
  collectible: false,
  textStatus: 'native',
};

const nautilus: DemoCard = {
  cardCode: '02BW053',
  name: 'Nautilus',
  cost: 7,
  attack: 0,
  health: 12,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Bilgewater'],
  keywords: ['Tough', 'Fearsome'],
  descriptionRaw: '',
  rarity: 'Champion',
  collectible: true,
  textStatus: 'attributes_only',
};

const zed: DemoCard = {
  cardCode: '01IO009',
  name: 'Zed',
  cost: 3,
  attack: 3,
  health: 2,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Ionia'],
  keywords: ['Quick Attack'],
  descriptionRaw: 'Attack: Summon an attacking Living Shadow with my stats.',
  rarity: 'Champion',
  collectible: true,
  textStatus: 'native',
};

const livingShadow: DemoCard = {
  cardCode: '01IO009T1',
  name: 'Living Shadow',
  cost: 0,
  attack: 3,
  health: 2,
  type: 'Unit',
  regions: ['Ionia'],
  keywords: ['Ephemeral'],
  descriptionRaw: '',
  collectible: false,
  textStatus: 'attributes_only',
};

const shadowshift: DemoCard = {
  cardCode: '01IO039',
  name: 'Shadowshift',
  cost: 3,
  attack: 0,
  health: 0,
  type: 'Spell',
  regions: ['Ionia'],
  keywords: ['Fast'],
  descriptionRaw: 'Recall an ally to summon a Living Shadow in its place.',
  collectible: true,
  textStatus: 'native',
};

const kaisa: DemoCard = {
  cardCode: '06SH009',
  name: "Kai'Sa",
  cost: 5,
  attack: 5,
  health: 5,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Shurima'],
  keywords: ['Evolve'],
  descriptionRaw: 'Evolve. When I level up, grant me a random keyword for each unique positive keyword among allies.',
  rarity: 'Champion',
  collectible: true,
  textStatus: 'native',
};

const teemo: DemoCard = {
  cardCode: '01PZ008',
  name: 'Teemo',
  cost: 1,
  attack: 1,
  health: 1,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Piltover & Zaun'],
  keywords: [],
  descriptionRaw: 'Nexus Strike: Plant 5 Poison Puffcaps on random cards in the enemy deck.',
  rarity: 'Champion',
  collectible: true,
  textStatus: 'native',
};

const preciousPet: DemoCard = {
  cardCode: '01NX015',
  name: 'Precious Pet',
  cost: 1,
  attack: 2,
  health: 1,
  type: 'Unit',
  regions: ['Noxus'],
  keywords: ['Fearsome'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

const kalista: DemoCard = {
  cardCode: '01SI030',
  name: 'Kalista',
  cost: 3,
  attack: 3,
  health: 4,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Shadow Isles'],
  keywords: ['Fearsome'],
  descriptionRaw: '',
  rarity: 'Champion',
  collectible: true,
  textStatus: 'attributes_only',
};

const seaScarab: DemoCard = {
  cardCode: '04SI015',
  name: 'Sea Scarab',
  cost: 2,
  attack: 2,
  health: 3,
  type: 'Unit',
  regions: ['Shadow Isles'],
  keywords: ['Deep', 'Last Breath'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

const beastBelow: DemoCard = {
  cardCode: '02BW041',
  name: 'The Beast Below',
  cost: 4,
  attack: 4,
  health: 4,
  type: 'Unit',
  regions: ['Bilgewater'],
  keywords: ['Deep'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'placeholder',
};

const greenglade: DemoCard = {
  cardCode: '01IO006',
  name: 'Greenglade Duo',
  cost: 2,
  attack: 2,
  health: 1,
  type: 'Unit',
  regions: ['Ionia'],
  keywords: ['Elusive'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

const navori: DemoCard = {
  cardCode: '01IO044',
  name: 'Navori Conspirator',
  cost: 2,
  attack: 2,
  health: 2,
  type: 'Unit',
  regions: ['Ionia'],
  keywords: ['Elusive'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

const silent: DemoCard = {
  cardCode: '01IO027',
  name: 'Silent Shadowseer',
  cost: 2,
  attack: 3,
  health: 1,
  type: 'Unit',
  regions: ['Ionia'],
  keywords: ['Elusive', 'Ephemeral'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

const ahri: DemoCard = {
  cardCode: '05IO004T2',
  name: 'Ahri',
  cost: 2,
  attack: 3,
  health: 3,
  type: 'Unit',
  supertype: 'Champion',
  regions: ['Ionia'],
  keywords: ['Quick Attack', 'Elusive'],
  descriptionRaw: '',
  rarity: 'Champion',
  collectible: false,
  textStatus: 'attributes_only',
};

const dancing: DemoCard = {
  cardCode: '04IO015',
  name: 'Dancing Droplet',
  cost: 1,
  attack: 1,
  health: 1,
  type: 'Unit',
  regions: ['Ionia'],
  keywords: ['Elusive'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

const shadowApprentice: DemoCard = {
  cardCode: '04IO014',
  name: 'Shadow Apprentice',
  cost: 1,
  attack: 1,
  health: 1,
  type: 'Unit',
  regions: ['Ionia'],
  keywords: ['Elusive'],
  descriptionRaw: '',
  collectible: true,
  textStatus: 'attributes_only',
};

export const demoCards = [
  yasuo,
  yasuoL2,
  lux,
  nautilus,
  zed,
  livingShadow,
  shadowshift,
  kaisa,
  teemo,
  preciousPet,
  kalista,
  seaScarab,
  beastBelow,
  greenglade,
  navori,
  silent,
  ahri,
  dancing,
  shadowApprentice,
];

const fearsomeCards = [preciousPet, nautilus, kalista];
const deepCards = [seaScarab, beastBelow];

export function demoAnswer(query: string): DemoAnswer {
  const q = query.toLowerCase();

  if (/fearsome/.test(q)) {
    return {
      kind: 'keyword',
      keyword: {
        name: 'Fearsome',
        description: 'Can only be blocked by enemies with 3 or more Power.',
      },
      cardCount: 88,
      cards: fearsomeCards,
    };
  }

  if (/living shadow|shadowshift/.test(q)) {
    return {
      kind: 'mentions',
      title: 'Cards that create or mention Living Shadow',
      mentions: [
        { card: zed, spans: ['Living Shadow', 'Living Shadows'] },
        { card: shadowshift, spans: ['Living Shadow'] },
        { card: livingShadow, spans: ['Living Shadow'] },
        { card: yasuoL2, spans: ['Yasuo'] },
      ],
    };
  }

  if (/deep/.test(q)) {
    return {
      kind: 'cards',
      title: 'Cards carrying the Deep keyword',
      cards: deepCards,
      note: 'Preview data: 9 cards in the full graph.',
    };
  }

  if (/elusive/.test(q) && /ionia/.test(q)) {
    return {
      kind: 'cards',
      title: 'Ionia · Elusive · cost ≤ 2',
      cards: [dancing, shadowApprentice, greenglade, navori, silent, ahri],
      note: 'Preview data: 13 cards in the full graph.',
    };
  }

  if (/yasuo/.test(q) && /(level|level 2)/.test(q)) {
    return {
      kind: 'cards',
      title: 'Yasuo · level 2',
      cards: [yasuoL2],
      note: '01IO015T1 · 4 mana · 5/5 · Quick Attack.',
    };
  }

  if (/yasuo/.test(q)) {
    return {
      kind: 'cards',
      title: 'Yasuo',
      cards: [yasuo, yasuoL2],
      note: 'Champion · Ionia · 4 mana.',
    };
  }

  if (/region|wilayah|sebaran/.test(q)) {
    return {
      kind: 'aggregate',
      title: 'Cards by region',
      rows: demoRegions,
    };
  }

  return {
    kind: 'cards',
    title: 'A glimpse of the archive',
    cards: [yasuo, lux, nautilus, zed, kaisa, teemo],
    note: 'Connect the API to explore all 2,512 cards.',
  };
}
