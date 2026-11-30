import cytoscape from 'cytoscape';
import type { ArchiveAnswer } from './archive-engine';
import type { Card, Catalog } from './catalog';

export type GraphNodeKind = 'region' | 'champion' | 'keyword' | 'card' | 'root';

export interface GraphNodeData {
  id: string;
  label: string;
  kind: GraphNodeKind;
  cardCode?: string;
  count?: number;
}

export interface GraphElement {
  data: GraphNodeData | Record<string, unknown>;
}

export interface GraphPayload {
  elements: GraphElement[];
  title: string;
  subtitle: string;
}

export interface GraphHandlers {
  onHover?: (data: GraphNodeData, position: { x: number; y: number }) => void;
  onLeave?: () => void;
  onSelect?: (data: GraphNodeData) => void;
  onBackground?: () => void;
}

interface NodeSpec {
  label: string;
  kind: GraphNodeKind;
  cardCode?: string;
  count?: number;
}

function nodeKey(kind: GraphNodeKind, value: string): string {
  return `${kind}:${value}`;
}

class GraphBuilder {
  private nodes = new Map<string, GraphNodeData>();
  private edges = new Map<string, GraphElement>();

  addNode(id: string, spec: NodeSpec): void {
    if (this.nodes.has(id)) return;
    this.nodes.set(id, {
      id,
      label: spec.label,
      kind: spec.kind,
      cardCode: spec.cardCode,
      count: spec.count,
    });
  }

  addEdge(source: string, target: string, kind: string): void {
    if (!this.nodes.has(source) || !this.nodes.has(target)) return;
    const id = `${source}->${target}:${kind}`;
    if (this.edges.has(id)) return;
    this.edges.set(id, {
      data: {
        id,
        source,
        target,
        kind,
      },
    });
  }

  nodeCount(): number {
    return this.nodes.size;
  }

  payload(title: string, subtitle: string): GraphPayload {
    return {
      title,
      subtitle,
      elements: [...[...this.nodes.values()].map((data) => ({ data })), ...this.edges.values()],
    };
  }
}

function baseChampions(catalog: Catalog): Card[] {
  return catalog.cards.filter(
    (card) => card.type === 'Unit' && card.supertype === 'Champion' && card.collectible,
  );
}

export function buildOverviewGraph(catalog: Catalog): GraphPayload {
  const builder = new GraphBuilder();
  const regions = new Set(catalog.meta.regions.map((region) => region.name));

  for (const region of catalog.meta.regions) {
    builder.addNode(nodeKey('region', region.name), {
      label: region.name,
      kind: 'region',
    });
  }

  const champions = baseChampions(catalog);
  for (const champion of champions) {
    const championId = nodeKey('card', champion.cardCode);
    builder.addNode(championId, {
      label: champion.name,
      kind: 'champion',
      cardCode: champion.cardCode,
    });
    const championRegions = champion.regions.length ? champion.regions : ['Runeterra'];
    for (const region of championRegions) {
      if (!regions.has(region)) {
        regions.add(region);
        builder.addNode(nodeKey('region', region), { label: region, kind: 'region' });
      }
      builder.addEdge(championId, nodeKey('region', region), 'region');
    }
  }

  return builder.payload(
    'Archive overview',
    `${catalog.meta.regions.length} regions · ${champions.length} champions · local preview`,
  );
}

function addCardNode(builder: GraphBuilder, card: Card, kind: GraphNodeKind = 'card'): string {
  const id = nodeKey('card', card.cardCode);
  builder.addNode(id, {
    label: card.name,
    kind,
    cardCode: card.cardCode,
  });
  return id;
}

function addRegionNodes(builder: GraphBuilder, card: Card, cardId: string, maxRegions = 4): void {
  const regions = card.regions.length ? card.regions : ['Runeterra'];
  for (const region of regions.slice(0, maxRegions)) {
    const regionId = nodeKey('region', region);
    builder.addNode(regionId, { label: region, kind: 'region' });
    builder.addEdge(cardId, regionId, 'region');
  }
}

function addKeywordNodes(builder: GraphBuilder, card: Card, cardId: string, maxKeywords = 4): void {
  for (const keyword of card.keywords.slice(0, maxKeywords)) {
    const keywordId = nodeKey('keyword', keyword);
    builder.addNode(keywordId, { label: keyword, kind: 'keyword' });
    builder.addEdge(cardId, keywordId, 'keyword');
  }
}

function addAssociatedNodes(builder: GraphBuilder, catalog: Catalog, card: Card, cardId: string): void {
  let added = 0;
  for (const code of card.associatedCardRefs) {
    if (added >= 4) break;
    const related = catalog.byCode.get(code);
    if (!related) continue;
    const relatedId = addCardNode(builder, related);
    builder.addEdge(cardId, relatedId, 'associated');
    addRegionNodes(builder, related, relatedId, 2);
    added += 1;
  }
}

export function buildAnswerGraph(catalog: Catalog, answer: ArchiveAnswer): GraphPayload {
  const builder = new GraphBuilder();

  if (answer.kind === 'aggregate') {
    const rootId = nodeKey('root', 'archive');
    builder.addNode(rootId, { label: 'Archive', kind: 'root', count: answer.total });
    for (const row of answer.rows || []) {
      const regionId = nodeKey('region', row.key);
      builder.addNode(regionId, { label: row.key, kind: 'region', count: row.count });
      builder.addEdge(rootId, regionId, 'region');
    }
    return builder.payload(
      answer.title,
      `${answer.rows?.length || 0} regions · ${answer.total.toLocaleString('id-ID')} cards`,
    );
  }

  const cards = answer.cards.slice(0, 12);
  if (!cards.length) {
    return {
      title: answer.title,
      subtitle: 'No graph nodes',
      elements: [],
    };
  }

  const cardIds = new Map<string, string>();
  for (const card of cards) {
    cardIds.set(card.cardCode, addCardNode(builder, card, card.cardCode === answer.focus?.cardCode ? 'champion' : 'card'));
  }

  for (const card of cards) {
    const cardId = cardIds.get(card.cardCode);
    if (!cardId) continue;
    addRegionNodes(builder, card, cardId);
    addKeywordNodes(builder, card, cardId);
  }

  if (answer.keyword) {
    const keywordId = nodeKey('keyword', answer.keyword.name);
    builder.addNode(keywordId, { label: answer.keyword.name, kind: 'keyword' });
    for (const card of cards) {
      const cardId = cardIds.get(card.cardCode);
      if (cardId) builder.addEdge(cardId, keywordId, 'keyword');
    }
  }

  if (answer.focus) {
    const focusId = cardIds.get(answer.focus.cardCode);
    if (focusId) {
      addAssociatedNodes(builder, catalog, answer.focus, focusId);
      if (!answer.focus.regions.length) {
        const regionId = nodeKey('region', 'Runeterra');
        builder.addNode(regionId, { label: 'Runeterra', kind: 'region' });
        builder.addEdge(focusId, regionId, 'region');
      }
    }
  } else if (cards[0]) {
    const firstId = cardIds.get(cards[0].cardCode);
    if (firstId) addAssociatedNodes(builder, catalog, cards[0], firstId);
  }

  return builder.payload(
    answer.title,
    `${cards.length} result cards · ${builder.nodeCount()} nodes`,
  );
}

const graphStyle = [
  {
    selector: 'node',
    style: {
      'background-color': '#2c5b60',
      'border-width': 1,
      'border-color': 'rgba(219, 229, 230, 0.28)',
      width: 9,
      height: 9,
      label: 'data(label)',
      color: '#b9c9cc',
      'font-family': 'Manrope, sans-serif',
      'font-size': 7,
      'text-valign': 'bottom',
      'text-halign': 'center',
      'text-margin-y': 5,
      'text-outline-width': 2,
      'text-outline-color': '#04090b',
      'text-opacity': 0.86,
      'min-zoomed-font-size': 7,
    },
  },
  {
    selector: 'node[kind = "root"]',
    style: {
      width: 30,
      height: 30,
      'background-color': '#c8b18a',
      'border-color': '#efe9dd',
      color: '#efe9dd',
      'font-family': 'Cinzel, serif',
      'font-size': 10,
      'text-valign': 'bottom',
      'text-margin-y': 8,
      'text-opacity': 1,
      'min-zoomed-font-size': 0,
    },
  },
  {
    selector: 'node[kind = "region"]',
    style: {
      width: 22,
      height: 22,
      'background-color': '#c8b18a',
      'border-color': 'rgba(239, 233, 221, 0.55)',
      color: '#efe9dd',
      'font-family': 'Cinzel, serif',
      'font-size': 10,
      'text-margin-y': 7,
      'text-opacity': 1,
      'min-zoomed-font-size': 0,
    },
  },
  {
    selector: 'node[kind = "champion"]',
    style: {
      width: 12,
      height: 12,
      'background-color': '#3c7f82',
      'border-color': '#9db4ba',
    },
  },
  {
    selector: 'node[kind = "keyword"]',
    style: {
      shape: 'diamond',
      width: 12,
      height: 12,
      'background-color': '#9db4ba',
      'border-color': '#dbe5e6',
      color: '#dbe5e6',
      'font-style': 'italic',
    },
  },
  {
    selector: 'node[kind = "card"]',
    style: {
      width: 8,
      height: 8,
      'background-color': '#5f7f86',
      'border-color': '#c8b18a',
      'text-opacity': 0,
    },
  },
  {
    selector: 'node:selected',
    style: {
      'border-width': 3,
      'border-color': '#f0d6a8',
    },
  },
  {
    selector: 'edge',
    style: {
      width: 1,
      'line-color': 'rgba(157, 180, 186, 0.16)',
      'curve-style': 'bezier',
      'target-arrow-shape': 'none',
      opacity: 0.9,
    },
  },
  {
    selector: 'edge[kind = "region"]',
    style: {
      'line-color': 'rgba(200, 177, 138, 0.3)',
    },
  },
  {
    selector: 'edge[kind = "keyword"]',
    style: {
      'line-color': 'rgba(157, 180, 186, 0.24)',
    },
  },
  {
    selector: 'edge[kind = "associated"]',
    style: {
      'line-color': 'rgba(95, 127, 134, 0.55)',
      'line-style': 'dashed',
    },
  },
];

export class GraphView {
  private cy: ReturnType<typeof cytoscape>;
  private observer: ResizeObserver;

  constructor(container: HTMLElement, handlers: GraphHandlers = {}) {
    this.cy = cytoscape({
      container,
      elements: [],
      style: graphStyle as never,
      minZoom: 0.2,
      maxZoom: 2.5,
      boxSelectionEnabled: false,
      autoungrabify: false,
    });

    this.cy.on('mouseover', 'node', (event: any) => {
      const position = event.target.renderedPosition();
      handlers.onHover?.(event.target.data(), position);
    });
    this.cy.on('mouseout', 'node', () => handlers.onLeave?.());
    this.cy.on('tap', 'node', (event: any) => handlers.onSelect?.(event.target.data()));
    this.cy.on('tap', (event: any) => {
      if (event.target === this.cy) handlers.onBackground?.();
    });

    this.observer = new ResizeObserver(() => {
      window.requestAnimationFrame(() => this.cy.resize());
    });
    this.observer.observe(container);
  }

  render(payload: GraphPayload): void {
    this.cy.elements().remove();
    if (payload.elements.length) {
      this.cy.add(payload.elements as never);
      this.cy
        .layout({
          name: 'cose',
          animate: false,
          fit: true,
          padding: 36,
          nodeRepulsion: 8000,
          idealEdgeLength: 96,
          edgeElasticity: 90,
          nestingFactor: 0.9,
          gravity: 0.16,
          numIter: 500,
          randomize: true,
          componentSpacing: 72,
        } as never)
        .run();
      this.cy.fit(undefined, 36);
    }
    this.cy.resize();
  }

  fit(): void {
    this.cy.fit(undefined, 36);
  }

  clearSelection(): void {
    this.cy.elements().unselect();
  }

  zoom(factor: number): void {
    const level = Math.min(2.5, Math.max(0.2, this.cy.zoom() * factor));
    this.cy.zoom({
      level,
      renderedPosition: { x: this.cy.width() / 2, y: this.cy.height() / 2 },
    });
  }

  destroy(): void {
    this.observer.disconnect();
    this.cy.destroy();
  }
}
