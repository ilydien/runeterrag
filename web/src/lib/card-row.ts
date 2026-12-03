import {
  type Card,
  type Catalog,
  cardText,
  escapeHtml,
  imageUrl,
  regionLabel,
  setLabel,
} from './catalog';

export interface CardRowOptions {
  variant?: 'chat' | 'atlas';
  lazy?: boolean;
}

function statsLabel(card: Card): string {
  if (card.type !== 'Unit') return '—';
  return `${card.attack} / ${card.health}`;
}

function keywordPills(card: Card): string {
  if (!card.keywords.length) return '';
  const shown = card.keywords.slice(0, 3);
  const extra = card.keywords.length - shown.length;
  return [
    ...shown.map((keyword) => `<span class="pill">${escapeHtml(keyword)}</span>`),
    extra > 0 ? `<span class="pill">+${extra}</span>` : '',
  ].join('');
}

function media(card: Card, lazy: boolean): string {
  return `
    <span class="card-row-media">
      <img
        src="${imageUrl(card.cardCode)}"
        alt=""
        width="192"
        height="289"
        loading="${lazy ? 'lazy' : 'eager'}"
        decoding="async"
      />
    </span>
  `;
}

export function cardRow(card: Card, catalog: Catalog, options: CardRowOptions = {}): string {
  const variant = options.variant || 'chat';
  const lazy = options.lazy !== false;
  const setName = setLabel(catalog, card.set);
  const meta = [setName, regionLabel(card), card.type, card.supertype].filter(Boolean).join(' · ');
  const text = cardText(card);

  if (variant === 'atlas') {
    return `
      <button class="card-row card-row--atlas" type="button" data-code="${escapeHtml(card.cardCode)}">
        ${media(card, lazy)}
        <span class="atlas-cell atlas-name">
          <span class="atlas-name-main">${escapeHtml(card.name)}</span>
          <span class="atlas-name-sub">${escapeHtml(card.cardCode)} · ${escapeHtml(setName)}</span>
        </span>
        <span class="atlas-cell atlas-cost" aria-label="Cost">${escapeHtml(card.cost)}</span>
        <span class="atlas-cell atlas-stats" aria-label="Attack and health">${statsLabel(card)}</span>
        <span class="atlas-cell atlas-ability">${escapeHtml(text)}</span>
        <span class="atlas-cell atlas-keywords">
          <span class="atlas-region">${escapeHtml(regionLabel(card))}</span>
          <span class="atlas-pills">${keywordPills(card)}</span>
        </span>
      </button>
    `;
  }

  return `
    <button class="card-row card-row--chat" type="button" data-code="${escapeHtml(card.cardCode)}">
      ${media(card, lazy)}
      <span class="card-row-main">
        <span class="card-row-heading">
          <span class="card-row-name">${escapeHtml(card.name)}</span>
          <span class="card-row-code">${escapeHtml(card.cardCode)}</span>
        </span>
        <span class="card-row-meta">${escapeHtml(meta)}</span>
        <span class="card-row-ability">${escapeHtml(text)}</span>
        <span class="card-row-tags">${keywordPills(card)}</span>
      </span>
      <span class="card-row-side">
        <span class="card-row-cost"><b>${escapeHtml(card.cost)}</b><small>cost</small></span>
        ${card.type === 'Unit'
          ? `<span class="card-row-stats"><b>${escapeHtml(statsLabel(card))}</b><small>ATK / HP</small></span>`
          : ''}
      </span>
    </button>
  `;
}

export function cardDetailHtml(card: Card, catalog: Catalog): string {
  const setName = setLabel(catalog, card.set);
  const levelup = card.levelupDescriptionRaw
    ? `<section class="detail-section"><span class="detail-label">Level up</span><p>${escapeHtml(card.levelupDescriptionRaw)}</p></section>`
    : '';
  const flavor = card.flavorText
    ? `<blockquote class="detail-flavor">${escapeHtml(card.flavorText)}</blockquote>`
    : '';
  const keywords = card.keywords.length
    ? `<div class="detail-section"><span class="detail-label">Keywords</span><div class="detail-pills">${card.keywords
        .map((keyword) => `<span class="pill">${escapeHtml(keyword)}</span>`)
        .join('')}</div></div>`
    : '';
  const spellSpeed = card.spellSpeed
    ? `<span class="detail-meta-value">${escapeHtml(card.spellSpeed)}</span>`
    : '';

  return `
    <div class="card-detail-grid">
      <figure class="card-detail-figure">
        <img src="${imageUrl(card.cardCode)}" alt="" width="192" height="289" decoding="async" />
        <figcaption>${escapeHtml(card.cardCode)}</figcaption>
      </figure>
      <div class="card-detail-copy">
        <p class="eyebrow">${escapeHtml(setName)} · ${escapeHtml(regionLabel(card))}</p>
        <h2>${escapeHtml(card.name)}</h2>
        <p class="card-detail-sub">${escapeHtml(card.type)}${card.supertype ? ` · ${escapeHtml(card.supertype)}` : ''}${
          card.rarity ? ` · ${escapeHtml(card.rarity)}` : ''
        }</p>

        <div class="detail-stats">
          <span><b>${escapeHtml(card.cost)}</b><small>Cost</small></span>
          <span><b>${card.type === 'Unit' ? escapeHtml(card.attack) : '—'}</b><small>Attack</small></span>
          <span><b>${card.type === 'Unit' ? escapeHtml(card.health) : '—'}</b><small>Health</small></span>
          ${spellSpeed ? `<span><b>${spellSpeed}</b><small>Speed</small></span>` : ''}
        </div>

        <section class="detail-section">
          <span class="detail-label">Card text</span>
          <p class="detail-ability">${escapeHtml(cardText(card))}</p>
        </section>
        ${levelup}
        ${flavor}
        ${keywords}

        <dl class="detail-meta">
          <div><dt>Set</dt><dd>${escapeHtml(setName)}</dd></div>
          <div><dt>Region</dt><dd>${escapeHtml(regionLabel(card))}</dd></div>
          <div><dt>Rarity</dt><dd>${escapeHtml(card.rarity || '—')}</dd></div>
          <div><dt>Artist</dt><dd>${escapeHtml(card.artistName || '—')}</dd></div>
          <div><dt>Collectible</dt><dd>${card.collectible ? 'Yes' : 'No'}</dd></div>
        </dl>
      </div>
    </div>
  `;
}

let activeDialog: HTMLDialogElement | null = null;
let dialogBody: HTMLElement | null = null;

export function openCardDialog(card: Card, catalog: Catalog): void {
  if (!activeDialog) {
    activeDialog = document.createElement('dialog');
    activeDialog.className = 'card-dialog';
    activeDialog.setAttribute('aria-label', 'Card details');
    activeDialog.innerHTML = `
      <div class="card-dialog-shell">
        <button class="card-dialog-close" type="button" aria-label="Close card details">×</button>
        <div class="card-dialog-body"></div>
      </div>
    `;
    document.body.append(activeDialog);
    dialogBody = activeDialog.querySelector('.card-dialog-body');
    activeDialog.querySelector('.card-dialog-close')?.addEventListener('click', () => activeDialog?.close());
    activeDialog.addEventListener('click', (event) => {
      if (event.target === activeDialog) activeDialog?.close();
    });
  }

  if (dialogBody) dialogBody.innerHTML = cardDetailHtml(card, catalog);
  if (!activeDialog.open) activeDialog.showModal();
  activeDialog.scrollTop = 0;
  activeDialog.querySelector<HTMLButtonElement>('.card-dialog-close')?.focus();
}
