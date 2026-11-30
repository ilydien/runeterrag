export function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat('id-ID').format(value);
}

function list(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];
}

export function cardTile(card: Record<string, any>): string {
  const code = escapeHtml(card.cardCode ?? '');
  const name = escapeHtml(card.name ?? 'Unknown card');
  const cost = card.cost ?? '—';
  const attack = card.attack ?? '—';
  const health = card.health ?? '—';
  const type = escapeHtml(card.type ?? 'Card');
  const regions = list(card.regions).map(escapeHtml).join(' · ') || 'Neutral';
  const keywords = list(card.keywords)
    .slice(0, 4)
    .map((keyword) => `<span class="pill">${escapeHtml(keyword)}</span>`)
    .join('');
  const description = card.descriptionRaw
    ? escapeHtml(card.descriptionRaw)
    : '<span class="muted">Stat-only card — no native text.</span>';
  const rarity = card.rarity && card.rarity !== 'None' ? escapeHtml(card.rarity) : '';

  return `
    <article class="card-tile" data-code="${code}" title="Open ${name}">
      <div class="card-top">
        <span class="cost-badge">${escapeHtml(cost)}</span>
        <span>${regions}</span>
        <span class="card-type">${type}</span>
      </div>
      <h4>${name}</h4>
      <div class="card-stats">
        <span>${escapeHtml(attack)} ATK</span>
        <span>${escapeHtml(health)} HP</span>
        ${rarity ? `<span>${rarity}</span>` : ''}
      </div>
      <p class="card-desc">${description}</p>
      <div class="card-keywords">${keywords}</div>
      <div class="card-code">${code}</div>
    </article>
  `;
}

export function cardsPanel(title: string, cards: Record<string, any>[], note = ''): string {
  const tiles = cards.length
    ? cards.map(cardTile).join('')
    : '<p class="muted">No cards in this view.</p>';

  return `
    <div class="result-block">
      <div class="result-head">
        <div>
          <span class="tag">Cards</span>
          <h3>${escapeHtml(title)}</h3>
        </div>
        <span class="result-count">${cards.length} cards</span>
      </div>
      ${note ? `<p class="muted" style="margin-bottom:1rem">${escapeHtml(note)}</p>` : ''}
      <div class="card-grid">${tiles}</div>
    </div>
  `;
}

export function keywordPanel(
  keyword: Record<string, any>,
  cardCount: number,
  cards: Record<string, any>[] = [],
): string {
  return `
    <div class="result-block">
      <div class="keyword-hero">
        <span class="tag">Keyword</span>
        <h3>${escapeHtml(keyword.name ?? 'Keyword')}</h3>
        <p class="keyword-desc">${escapeHtml(keyword.description ?? 'No description available.')}</p>
        <p class="muted">${formatNumber(cardCount)} cards carry this keyword in the archive.</p>
      </div>
      ${cards.length ? `<div class="card-grid">${cards.map(cardTile).join('')}</div>` : ''}
    </div>
  `;
}

export function barsMarkup(rows: { key: string; count: number }[]): string {
  const max = Math.max(1, ...rows.map((row) => Number(row.count) || 0));
  return rows.length
    ? rows
        .map(
          (row) => `
            <div class="bar-row">
              <span class="bar-label" title="${escapeHtml(row.key)}">${escapeHtml(row.key)}</span>
              <span class="bar-track">
                <span class="bar-fill" style="width:${Math.max(2, (Number(row.count) / max) * 100)}%"></span>
              </span>
              <span class="bar-value">${formatNumber(Number(row.count))}</span>
            </div>
          `,
        )
        .join('')
    : '<p class="muted">No aggregate data.</p>';
}

export function barsPanel(
  title: string,
  rows: { key: string; count: number }[],
  label = 'cards',
): string {
  return `
    <div class="result-block">
      <div class="result-head">
        <div>
          <span class="tag">Aggregate</span>
          <h3>${escapeHtml(title)}</h3>
        </div>
        <span class="result-count">${rows.length} entries · ${label}</span>
      </div>
      <div class="bar-chart">${barsMarkup(rows)}</div>
    </div>
  `;
}

export function mentionsPanel(
  title: string,
  mentions: { card: Record<string, any>; spans?: string[] }[],
): string {
  const rows = mentions.length
    ? mentions
        .map((item) => {
          const card = item.card || {};
          const spans = (item.spans || []).join(', ');
          return `
            <a class="mention-row" data-code="${escapeHtml(card.cardCode ?? '')}">
              <span class="mention-name">${escapeHtml(card.name ?? 'Unknown card')}</span>
              <span class="mention-code">${escapeHtml(card.cardCode ?? '')}</span>
              <span class="mention-spans">${escapeHtml(spans)}</span>
            </a>
          `;
        })
        .join('')
    : '<p class="muted">No references found.</p>';

  return `
    <div class="result-block">
      <div class="result-head">
        <div>
          <span class="tag">References</span>
          <h3>${escapeHtml(title)}</h3>
        </div>
        <span class="result-count">${mentions.length} sources</span>
      </div>
      <div class="mention-list">${rows}</div>
    </div>
  `;
}

export function detailPanel(
  card: Record<string, any>,
  associated: Record<string, any>[] = [],
): string {
  const assoc = associated.length
    ? associated
        .map(
          (item) => `
            <a class="mention-row" data-code="${escapeHtml(item.cardCode ?? '')}">
              <span class="mention-name">${escapeHtml(item.name ?? 'Unknown card')}</span>
              <span class="mention-code">${escapeHtml(item.type ?? '')}</span>
              <span class="mention-spans">${escapeHtml(item.role ?? '')}</span>
            </a>
          `,
        )
        .join('')
    : '';

  return `
    <div class="result-block">
      <div class="result-head">
        <div>
          <span class="tag">Card</span>
          <h3>${escapeHtml(card.name ?? 'Card')}</h3>
        </div>
        <span class="result-count">${escapeHtml(card.cardCode ?? '')}</span>
      </div>
      <div class="card-grid">${cardTile(card)}</div>
      ${
        assoc
          ? `<h3 style="margin:1.4rem 0 .8rem">Associated cards</h3><div class="mention-list">${assoc}</div>`
          : ''
      }
    </div>
  `;
}

export function loadingPanel(query: string): string {
  return `
    <div class="loading">
      <div class="rune-spinner"></div>
      <p>Consulting the archive…</p>
      <code>${escapeHtml(query)}</code>
    </div>
  `;
}

export function emptyPanel(): string {
  return `
    <div class="empty-state">
      <svg class="empty-rune" viewBox="0 0 64 64" fill="none" aria-hidden="true">
        <circle cx="32" cy="32" r="24" stroke="currentColor" stroke-width="1.2" opacity=".5"/>
        <path d="M32 8v48M8 32h48M15 15l34 34M49 15L15 49" stroke="currentColor" stroke-width="1" opacity=".35"/>
        <path d="M32 20l10 12-10 12-10-12z" stroke="currentColor" stroke-width="1.4"/>
      </svg>
      <p>The archive is listening. Ask about a card, a keyword, a region, or a hidden reference.</p>
    </div>
  `;
}

export function errorPanel(message: string): string {
  return `
    <div class="error-panel">
      <span class="tag">No answer</span>
      <h3>The thread could not be found</h3>
      <p>${escapeHtml(message)}</p>
      <p class="muted">Try one of the example questions below, or check that the graph API is running.</p>
    </div>
  `;
}

export function offlineNote(): string {
  return '<div class="offline-note">Graph offline — showing a curated preview. Start the API for live answers.</div>';
}
