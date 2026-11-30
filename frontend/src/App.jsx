import { useRef, useState } from 'react';
import { ArrowUpRight, Check, ChevronLeft, ChevronRight, Circle, ExternalLink, LoaderCircle, Search, Sparkles, Youtube } from 'lucide-react';

const defaultStages = [
  { id: 'search', title: 'Searching the web', detail: 'Finding trusted product roundups and reviews.' },
  { id: 'extract', title: 'Reading product reviews', detail: 'Pulling out features, pros, and cons.' },
  { id: 'compare', title: 'Comparing your options', detail: 'Gemini weighs the details against your request.' },
  { id: 'youtube', title: 'Finding a video review', detail: 'Looking for a useful review on YouTube.' },
  { id: 'recommendation', title: 'Preparing your shortlist', detail: 'Putting the results together for you.' },
  { id: 'email', title: 'Sending your email', detail: 'Sharing the recommendation with you.' },
];

function App() {
  const [query, setQuery] = useState('');
  const [email, setEmail] = useState('');
  const [status, setStatus] = useState('idle');
  const [stages, setStages] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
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
    setStatus('running'); setStages({}); setResult(null); setError('');
    try {
      const response = await fetch('http://localhost:8000/api/recommend', {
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
          if (eventData.type === 'result') setResult(eventData.result);
          if (eventData.type === 'error') throw new Error(eventData.message);
        }
      }
      setStatus('complete');
    } catch (err) {
      setError(err.message || 'Something went wrong. Please try again.'); setStatus('error');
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
          <div className="search-intro"><div className="eyebrow">PRODUCT RESEARCH, MADE SIMPLE</div><h1>What are you looking for?</h1><p>Tell us what you need. We’ll find a few good options and explain the tradeoffs.</p></div>
          <label htmlFor="query">Describe what you have in mind</label>
          <div className="query-field"><Search size={20} /><input id="query" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="A quiet espresso machine under $500" required minLength={3} maxLength={500} /><button className="submit-button" disabled={status === 'running'}>{status === 'running' ? <>Researching <LoaderCircle className="spin" size={17} /></> : <>Find my shortlist <ArrowUpRight size={17} /></>}</button></div>
          <div className="form-bottom"><div className="email-input"><span>Email me the results (optional)</span><input type="email" aria-label="Email address (optional)" placeholder="you@example.com" value={email} onChange={(e) => setEmail(e.target.value)} /></div><div className="privacy-note">A few minutes of research, a much easier decision.</div></div>
        </form>
      </section>

      {(status === 'running' || status === 'complete' || status === 'error') && <section className="results-area" aria-live="polite">
        <div className="section-heading"><div><div className="eyebrow">YOUR RESEARCH</div><h2>{status === 'running' ? 'We’re on it.' : status === 'error' ? 'We hit a snag.' : 'Your research is ready.'}</h2></div>{status === 'running' && <div className="live-pill"><span className="pulse" /> LIVE UPDATES</div>}</div>
        <div className="progress-card"><div className="progress-track"><div className="progress-fill" style={{ width: `${Math.round(Object.values(stages).filter((s) => s === 'complete').length / stageList.length * 100)}%` }} /></div><div className="stage-list">{stageList.map((stage) => {
          const state = stages[stage.id] || 'waiting';
          return <div className={`stage-row ${state}`} key={stage.id}><div className="stage-icon">{state === 'complete' ? <Check size={15} /> : state === 'running' ? <LoaderCircle size={15} className="spin" /> : <Circle size={12} />}</div><div className="stage-copy"><strong>{stage.title}</strong><span>{state === 'running' ? stage.detail : state === 'complete' ? 'Done' : 'Up next'}</span></div>{state === 'running' && <span className="working-label">IN PROGRESS</span>}</div>;
        })}</div>{status === 'error' && <div className="error-box">{error}<span>Check that the backend is running and your API keys are configured.</span></div>}</div>

        {best && <><div className="winner-card"><div className="winner-label"><Sparkles size={14} /> TOP PICK FOR YOU</div><h3>{best.product_name}</h3><p>{best.justification}</p>{result.youtube_link && <a className="video-link" href={result.youtube_link} target="_blank" rel="noreferrer"><Youtube size={17} /> Watch a review <ExternalLink size={14} /></a>}</div>
          <div className="products-heading"><div><div className="eyebrow">THE SHORTLIST</div><h2>Options worth a closer look</h2></div><div className="carousel-controls"><span>{products.length} products found</span>{products.length > 1 && <div className="carousel-buttons"><button type="button" aria-label="Show previous products" onClick={() => moveProducts(-1)}><ChevronLeft size={19} /></button><button type="button" aria-label="Show next products" onClick={() => moveProducts(1)}><ChevronRight size={19} /></button></div>}</div></div>
          <div className="product-grid" ref={productsTrack} aria-label="Product shortlist">{products.map((product, i) => <article className="product-card" key={`${product.title}-${i}`}><div className="product-top"><span className="product-number">0{i + 1}</span>{product.score > 0 && <span className="score">★ {Number(product.score).toFixed(1)}</span>}</div><h3>{product.title}</h3><p>{product.content}</p><div className="pros-cons">{product.pros?.length > 0 && <div><strong>What stands out</strong>{product.pros.slice(0, 3).map((x) => <span key={x}><Check size={13} />{x}</span>)}</div>}{product.cons?.length > 0 && <div className="cons"><strong>Keep in mind</strong>{product.cons.slice(0, 2).map((x) => <span key={x}><ChevronRight size={13} />{x}</span>)}</div>}</div>{product.url && <a href={product.url} target="_blank" rel="noreferrer" className="source-link">Read original source <ArrowUpRight size={14} /></a>}</article>)}</div>
          {comparisons.length > 0 && <details className="comparison-details"><summary>See detailed comparisons</summary><div className="comparison-list">{comparisons.map((item) => <article key={item.product_name}><strong>{item.product_name}</strong><p>{item.reviews_summary}</p><div className="rating-row">{Object.entries(item.ratings_comparison || {}).map(([name, value]) => <span key={name}>{name.replaceAll('_', ' ')} <b>{value}/5</b></span>)}</div></article>)}</div></details>}
        </>}
      </section>}
      {status === 'idle' && <section className="trust-row"><div><span className="trust-icon">01</span><strong>We research</strong><span>Search trusted reviews across the web.</span></div><div><span className="trust-icon">02</span><strong>We compare</strong><span>See the strengths and tradeoffs.</span></div><div><span className="trust-icon">03</span><strong>You decide</strong><span>Get a clear recommendation with sources.</span></div></section>}
    </main><footer><a className="brand" href="#top"><span className="brand-icon">s</span>Shopgent</a><span>Made for more confident choices.</span></footer>
  </div>;
}

export default App;
