import { useRef, useState } from 'react';
import { ArrowUpRight, Check, ChevronLeft, ChevronRight, Circle, ExternalLink, LoaderCircle, Search, Sparkles, Youtube } from 'lucide-react';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

const defaultStages = [
  { id: 'search', title: 'Searching the web', detail: 'Finding trusted product roundups and reviews.' },
  { id: 'extract', title: 'Researching products and listings', detail: 'Checking exact Amazon.in and Flipkart product pages.' },
  { id: 'compare', title: 'Comparing your options', detail: 'Gemini weighs the details against your request.' },
  { id: 'youtube', title: 'Finding a video review', detail: 'Looking for a useful review on YouTube.' },
  { id: 'recommendation', title: 'Preparing your shortlist', detail: 'Putting the results together for you.' },
  { id: 'email', title: 'Sending your email', detail: 'Sharing the recommendation with you.' },
];

function ProductSources({ product }) {
  const sources = [...(product.sources || [])];
  if (product.url && !sources.some((source) => source.url === product.url)) {
    sources.unshift({ title: 'Original source', url: product.url });
  }
  if (sources.length === 0) return null;
  return <details className="product-sources"><summary>View sources ({sources.length} site{sources.length === 1 ? '' : 's'})</summary><div>{sources.map((source) => {
    let domain = 'Source';
    try { domain = new URL(source.url).hostname.replace(/^www\./, ''); } catch {}
    return <a href={source.url} target="_blank" rel="noreferrer" key={source.url}><span>{source.title || domain}<small>{domain}</small>{source.evidence && <small className="source-evidence">{source.evidence.slice(0, 180)}{source.evidence.length > 180 ? '…' : ''}</small>}</span><ExternalLink size={14} /></a>;
  })}</div></details>;
}

function WhereToBuy({ product, listings, onRefresh, refreshing, error }) {
  const options = Array.isArray(listings) ? listings : [];
  const eligiblePrices = options
    .filter((item) => item.listing_url && item.current_price != null && item.availability !== 'out_of_stock')
    .map((item) => Number(item.current_price));
  const lowest = eligiblePrices.length ? Math.min(...eligiblePrices) : null;
  const formatPrice = (price) => `Rs ${new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 }).format(price)}`;

  return <section className="where-to-buy" aria-label={`Where to buy ${product.title}`}>
    <div className="where-to-buy-heading"><h4>Where to buy</h4><button type="button" onClick={() => onRefresh(product)} disabled={refreshing}>{refreshing ? <><LoaderCircle className="spin" size={14} /> Checking</> : 'Refresh'}</button></div>
    <div className="marketplace-options">{options.map((item) => {
      const isLowest = lowest != null && item.current_price != null && Number(item.current_price) === lowest && item.availability !== 'out_of_stock';
      return <div className={`marketplace-option ${isLowest ? 'lowest-price' : ''}`} key={item.marketplace}>
        <div className="marketplace-option-row">
          <strong>{item.marketplace}:</strong>
          <span className="marketplace-price">{item.current_price != null ? formatPrice(item.current_price) : item.listing_url ? 'Price unavailable' : 'Not found'}</span>
          {isLowest && <span className="lowest-price-badge">Lowest</span>}
          {item.listing_url ? <a className="marketplace-link" href={item.listing_url} target="_blank" rel="noreferrer">View <ExternalLink size={13} /></a> : <span />}
        </div>
      </div>;
    })}</div>
    {error && <p className="marketplace-error">{error}</p>}
  </section>;
}

function SourceRatingLine({ comparison, products }) {
  const normalize = (value) => (value || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const target = normalize(comparison.product_name);
  const product = products.find((item) => {
    const title = normalize(item.title);
    return title === target || (title.length >= 8 && target.length >= 8 && (title.includes(target) || target.includes(title)));
  });
  if (!product || !(product.score > 0)) return null;
  const rating = product.score_scale ? `${product.score}/${product.score_scale}` : `${product.score} (source scale not stated)`;
  return <div className="source-rating-line">Source rating from review pages: <strong>{rating}</strong>{product.review_count > 0 && <span> based on {product.review_count} reviews</span>}</div>;
}

function App() {
  const [query, setQuery] = useState('');
  const [email, setEmail] = useState('');
  const [status, setStatus] = useState('idle');
  const [stages, setStages] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [activities, setActivities] = useState([]);
  const [listingOverrides, setListingOverrides] = useState({});
  const [refreshingListings, setRefreshingListings] = useState({});
  const [listingErrors, setListingErrors] = useState({});
  const productsTrack = useRef(null);

  function moveProducts(direction) {
    const track = productsTrack.current;
    if (!track) return;
    const card = track.querySelector('.product-card');
    const gap = Number.parseFloat(getComputedStyle(track).columnGap) || 0;
    track.scrollBy({ left: direction * ((card?.getBoundingClientRect().width || track.clientWidth) + gap), behavior: 'smooth' });
  }

  async function startSearch(event) {
    event.preventDefault();
    if (!query.trim() || status === 'running') return;
    setStatus('running'); setStages({}); setResult(null); setError(''); setActivities([]); setListingOverrides({}); setListingErrors({});
    try {
      const response = await fetch(`${API_BASE_URL}/api/recommend`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query.trim(), email: email.trim() || null }),
      });
      if (!response.ok || !response.body) throw new Error(`Could not start the search (${response.status}). Is the backend running?`);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const packets = buffer.split('\n\n'); buffer = packets.pop() || '';
        for (const packet of packets) {
          const line = packet.split('\n').find((part) => part.startsWith('data: '));
          if (!line) continue;
          const eventData = JSON.parse(line.slice(6));
          if (eventData.type === 'stage') setStages((current) => ({ ...current, [eventData.stage]: eventData.status }));
          if (eventData.type === 'activity') setActivities((current) => [...current, { ...eventData, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) }].slice(-16));
          if (eventData.type === 'result') setResult(eventData.result);
          if (eventData.type === 'error') throw new Error(eventData.message);
        }
      }
      setStatus('complete');
    } catch (err) {
      setError(err.message || 'Something went wrong. Please try again.'); setStatus('error');
    }
  }

  async function refreshMarketplaceListings(product) {
    setRefreshingListings((current) => ({ ...current, [product.title]: true }));
    setListingErrors((current) => ({ ...current, [product.title]: '' }));
    try {
      const response = await fetch(`${API_BASE_URL}/api/marketplaces/refresh`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: product.title, highlights: product.highlights || {} }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'Could not refresh marketplace listings.');
      setListingOverrides((current) => ({ ...current, [product.title]: payload.where_to_buy || [] }));
    } catch (refreshError) {
      setListingErrors((current) => ({ ...current, [product.title]: refreshError.message || 'Could not refresh marketplace listings.' }));
    } finally {
      setRefreshingListings((current) => ({ ...current, [product.title]: false }));
    }
  }

  const best = result?.best_product;
  const products = result?.products || result?.product_schema || [];
  const comparisons = result?.comparison || [];
  const stageList = defaultStages.filter((stage) => stage.id !== 'email' || email.trim());

  return <div className="page-shell">
    <header className="topbar"><a className="brand" href="#top"><span className="brand-icon">s</span>Shopgent</a><div className="top-note">A little research goes a long way</div></header>
    <main id="top">
      <section className="hero">
        <form className="search-card" onSubmit={startSearch}>
          <div className="search-intro"><div className="eyebrow">PRODUCT RESEARCH, MADE SIMPLE</div><h1>What are you looking for?</h1><p>Tell us what you need. We will find a few good options and explain the tradeoffs.</p></div>
          <label htmlFor="query">Describe what you have in mind</label>
          <div className="query-field"><Search size={20} /><input id="query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="A quiet espresso machine under INR 40,000" required minLength={3} maxLength={500} /><button className="submit-button" disabled={status === 'running'}>{status === 'running' ? <>Researching <LoaderCircle className="spin" size={17} /></> : <>Find my shortlist <ArrowUpRight size={17} /></>}</button></div>
          <div className="form-bottom"><div className="email-input"><span>Email me the results (optional)</span><input type="email" aria-label="Email address (optional)" placeholder="you@example.com" value={email} onChange={(event) => setEmail(event.target.value)} /></div><div className="privacy-note">A few minutes of research, a much easier decision.</div></div>
        </form>
      </section>

      {(status === 'running' || status === 'complete' || status === 'error') && <section className="results-area" aria-live="polite">
        <div className="section-heading"><div><div className="eyebrow">YOUR RESEARCH</div><h2>{status === 'running' ? 'We’re on it.' : status === 'error' ? 'We hit a snag.' : 'Your research is ready.'}</h2></div>{status === 'running' && <div className="live-pill"><span className="pulse" /> LIVE UPDATES</div>}</div>
        <div className="workflow-layout">
          <div className="progress-card"><div className="progress-track"><div className="progress-fill" style={{ width: `${Math.round(Object.values(stages).filter((s) => s === 'complete').length / stageList.length * 100)}%` }} /></div><div className="stage-list">{stageList.map((stage) => {
            const state = stages[stage.id] || 'waiting';
            return <div className={`stage-row ${state}`} key={stage.id}><div className="stage-icon">{state === 'complete' ? <Check size={15} /> : state === 'running' ? <LoaderCircle size={15} className="spin" /> : <Circle size={12} />}</div><div className="stage-copy"><strong>{stage.title}</strong><span>{state === 'running' ? stage.detail : state === 'complete' ? 'Done' : 'Up next'}</span></div>{state === 'running' && <span className="working-label">IN PROGRESS</span>}</div>;
          })}</div></div>
          <div className="activity-log" aria-live="polite" aria-label="Live research activity"><div className="activity-log-heading"><strong>Research activity</strong><span>{status === 'running' ? 'LIVE' : 'LOG'}</span></div>{activities.length > 0 ? <ol>{activities.slice(-8).map((activity, index) => <li key={`${activity.stage}-${index}`}><span className="activity-mark" /><div className="activity-entry"><p>{activity.message}</p>{activity.source_url?.startsWith('https://') && <a href={activity.source_url} target="_blank" rel="noreferrer">{activity.source_title || activity.source_domain}<small>{activity.source_domain}</small></a>}<time>{activity.time}</time></div></li>)}</ol> : <p className="activity-empty">Waiting for the first research update…</p>}</div>
        </div>
        {status === 'error' && <div className="error-box">{error}<span>Check that the backend is running and your API keys are configured.</span></div>}

        {best && <div className="winner-card"><div className="winner-label"><Sparkles size={14} /> RANKED #1 · TOP PICK FOR YOU</div><h3>{best.product_name}</h3><p>{best.justification}</p><SourceRatingLine comparison={{ product_name: best.product_name }} products={products} />{result.youtube_link && <a className="video-link" href={result.youtube_link} target="_blank" rel="noreferrer"><Youtube size={17} /> Watch a review <ExternalLink size={14} /></a>}</div>}
        {products.length > 0 && <>
          <div className="products-heading"><div><div className="eyebrow">THE SHORTLIST</div><h2>Options worth a closer look</h2></div><div className="carousel-controls"><span>{products.length} products found</span>{products.length > 1 && <div className="carousel-buttons"><button type="button" aria-label="Show previous products" onClick={() => moveProducts(-1)}><ChevronLeft size={19} /></button><button type="button" aria-label="Show next products" onClick={() => moveProducts(1)}><ChevronRight size={19} /></button></div>}</div></div>
          <div className="product-grid" ref={productsTrack} aria-label="Product shortlist">{products.map((product, i) => <article className="product-card" key={`${product.title}-${i}`}><div className="product-top"><span className={`product-number ${product.rank ? '' : 'unranked'}`} title={product.rank_reason || 'Not enough sourced review evidence to rank this product'}>{product.rank ? `#${product.rank}` : 'Unranked'}</span>{product.score > 0 && <span className="score">★ {product.score}{product.score_scale ? `/${product.score_scale}` : ''}</span>}</div>{product.rank_reason && <div className="rank-note">{product.rank_reason}</div>}<h3>{product.title}</h3><p>{product.content}</p><div className="pros-cons">{product.pros?.length > 0 && <div><strong>What stands out</strong>{product.pros.slice(0, 3).map((x) => <span key={x}><Check size={13} />{x}</span>)}</div>}{product.cons?.length > 0 && <div className="cons"><strong>Keep in mind</strong>{product.cons.slice(0, 2).map((x) => <span key={x}><ChevronRight size={13} />{x}</span>)}</div>}</div><WhereToBuy product={product} listings={listingOverrides[product.title] || product.where_to_buy || []} onRefresh={refreshMarketplaceListings} refreshing={refreshingListings[product.title]} error={listingErrors[product.title]} /><ProductSources product={product} /></article>)}</div>
          {comparisons.length > 0 && <details className="comparison-details"><summary>See detailed comparisons</summary><div className="comparison-list">{comparisons.map((item) => { const overallRating = item.ratings_comparison?.overall_rating; const attributes = Object.entries(item.specs_comparison || {}).filter(([, value]) => value !== null && value !== undefined && value !== ''); const sourceProduct = products.find((product) => (product.title || '').replace(/[^a-z0-9]/gi, '').toLowerCase() === (item.product_name || '').replace(/[^a-z0-9]/gi, '').toLowerCase()); return <article key={item.product_name}><strong>{item.product_name}</strong><p>{item.reviews_summary}</p>{sourceProduct && <ProductSources product={sourceProduct} />}<SourceRatingLine comparison={item} products={products} />{attributes.length > 0 && <div className="spec-row">{attributes.map(([name, value]) => <span key={name}><b>{name.replace(/_/g, ' ')}</b>{String(value)}</span>)}</div>}{overallRating !== null && overallRating !== undefined && overallRating !== 0 && <div className="rating-row"><span>Overall Rating <b>{overallRating}/5</b></span></div>}</article>; })}</div></details>}
        </>}
        {status === 'complete' && !best && <div className="empty-results"><strong>{products.length > 0 ? 'Not enough evidence to rank a #1 pick.' : 'No exact marketplace listing was verified.'}</strong><span>{products.length > 0 ? 'A top pick needs at least three matching citations across three distinct domains. Marketplace ratings help break ties when available.' : 'Shopgent could not match the discovered products to Amazon.in or Flipkart product pages. Try including the exact model or variant in your search.'}</span></div>}
      </section>}
      {status === 'idle' && <section className="trust-row"><div><span className="trust-icon">01</span><strong>We research</strong><span>Search trusted reviews across the web.</span></div><div><span className="trust-icon">02</span><strong>We compare</strong><span>See the strengths and tradeoffs.</span></div><div><span className="trust-icon">03</span><strong>You decide</strong><span>Get a clear recommendation with sources.</span></div></section>}
    </main><footer><a className="brand" href="#top"><span className="brand-icon">s</span>Shopgent</a><span>Made for more confident choices.</span></footer>
  </div>;
}

export default App;
