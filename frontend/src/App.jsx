import { useState, useEffect, useRef } from 'react'
import './styles.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

const NAV = [
  { id: 'chat', label: 'Analyst Chat', desc: 'Ask questions about churn risk, segments, and drivers.' },
  { id: 'whatif', label: 'Risk Simulator', desc: 'Score existing customers or new prospects with no ID.' },
  { id: 'dataset', label: 'Dataset Overview', desc: 'Baseline metrics and segment churn rates.' },
]

const PROMPTS = [
  { label: 'Top risk customers', query: 'Which customers are most likely to churn?' },
  { label: 'Churn drivers', query: 'What are the top drivers increasing churn risk?' },
  { label: 'Revenue at risk', query: 'Show me revenue trend for high-risk customers' },
  { label: 'Cohort analysis', query: 'Show customer tenure cohort analysis and retention curves' },
  { label: 'What-if: 7590-VHVEG', query: "What happens to customer 7590-VHVEG's risk if they switch to a Two-year contract with Tech Support?" },
  { label: 'New customer score', query: 'Score a new customer with no ID: month-to-month fiber, electronic check, $70/month, no tech support, tenure 0' },
  { label: 'Executive briefing', query: 'Give me an executive competitive summary of churn risks and revenue exposure' },
  { label: 'Best customers', query: 'Which is the best customer?' },
]

function RenderMarkdown({ content }) {
  if (!content) return null
  const lines = content.split('\n')
  const elements = []
  let tableRows = []
  let inTable = false

  lines.forEach((line, idx) => {
    const trimmed = line.trim()
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      inTable = true
      if (!trimmed.includes('---')) {
        const cells = trimmed.split('|').filter((_, i, arr) => i > 0 && i < arr.length - 1).map(c => c.trim())
        tableRows.push(cells)
      }
      return
    } else if (inTable) {
      inTable = false
      if (tableRows.length > 0) {
        const header = tableRows[0]
        const body = tableRows.slice(1)
        elements.push(
          <table key={`table-${idx}`}>
            <thead><tr>{header.map((h, hi) => <th key={hi}>{formatText(h)}</th>)}</tr></thead>
            <tbody>{body.map((row, ri) => (
              <tr key={ri}>{row.map((cell, ci) => <td key={ci}>{formatText(cell)}</td>)}</tr>
            ))}</tbody>
          </table>
        )
        tableRows = []
      }
    }
    if (trimmed.startsWith('### ')) elements.push(<h3 key={idx}>{formatText(trimmed.slice(4))}</h3>)
    else if (trimmed.startsWith('#### ')) elements.push(<h4 key={idx}>{formatText(trimmed.slice(5))}</h4>)
    else if (trimmed.startsWith('- ')) elements.push(<li key={idx}>{formatText(trimmed.slice(2))}</li>)
    else if (trimmed.length > 0) elements.push(<p key={idx}>{formatText(trimmed)}</p>)
  })

  if (inTable && tableRows.length > 0) {
    const header = tableRows[0]
    const body = tableRows.slice(1)
    elements.push(
      <table key="table-end">
        <thead><tr>{header.map((h, hi) => <th key={hi}>{formatText(h)}</th>)}</tr></thead>
        <tbody>{body.map((row, ri) => (
          <tr key={ri}>{row.map((cell, ci) => <td key={ci}>{formatText(cell)}</td>)}</tr>
        ))}</tbody>
      </table>
    )
  }
  return <div className="markdown-content">{elements}</div>
}

function formatText(str) {
  if (!str) return ''
  const parts = []
  let remaining = str
  let key = 0
  while (remaining.length > 0) {
    const boldMatch = remaining.match(/\*\*(.*?)\*\*/)
    const codeMatch = remaining.match(/`(.*?)`/)
    let match = null, type = null
    if (boldMatch && (!codeMatch || boldMatch.index < codeMatch.index)) { match = boldMatch; type = 'bold' }
    else if (codeMatch) { match = codeMatch; type = 'code' }
    if (!match) { parts.push(remaining); break }
    if (match.index > 0) parts.push(remaining.substring(0, match.index))
    if (type === 'bold') parts.push(<strong key={key++}>{match[1]}</strong>)
    else parts.push(<code key={key++}>{match[1]}</code>)
    remaining = remaining.substring(match.index + match[0].length)
  }
  return parts
}

function InlineChart({ chart }) {
  if (!chart?.data?.length) return null
  const values = chart.data.map(v => Number(v) || 0)
  const max = Math.max(...values, 1)
  const palette = ['#1d4ed8', '#059669', '#d97706', '#dc2626', '#7c3aed', '#0891b2', '#be185d', '#64748b']

  if (chart.type === 'pie') {
    const total = values.reduce((a, b) => a + b, 0) || 1
    let cursor = 0
    const stops = values.map((v, i) => {
      const start = cursor
      cursor += (v / total) * 100
      return `${palette[i % palette.length]} ${start}% ${cursor}%`
    })
    return (
      <div className="chart-card">
        <div className="chart-title">{chart.title}</div>
        <div className="pie-wrap">
          <div className="pie" style={{ background: `conic-gradient(${stops.join(', ')})` }} />
          <ul className="pie-legend">
            {chart.labels.map((label, i) => (
              <li key={label}>
                <span className="swatch" style={{ background: palette[i % palette.length] }} />
                {label}: {values[i]}{chart.unit || ''}
              </li>
            ))}
          </ul>
        </div>
      </div>
    )
  }

  return (
    <div className="chart-card">
      <div className="chart-title">{chart.title}</div>
      <div className="bar-chart">
        {chart.labels.map((label, i) => (
          <div className="bar-row" key={`${label}-${i}`}>
            <div className="bar-label">{label}</div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.max(4, (values[i] / max) * 100)}%` }} />
            </div>
            <div className="bar-value">{values[i]}{chart.unit || ''}</div>
          </div>
        ))}
      </div>
    </div>
  )
}

function LiveProcessing({ progress }) {
  if (!progress) return null
  const { steps, planSteps, status } = progress

  return (
    <div className="live-processing">
      {status && <div className="live-status">{status}</div>}
      {planSteps?.length > 0 && (
        <div className="live-plan">
          <div className="live-section-label">Plan</div>
          {planSteps.map((step, i) => (
            <div key={i} className="live-step done">{step}</div>
          ))}
        </div>
      )}
      {steps?.length > 0 && (
        <div className="live-steps">
          <div className="live-section-label">Pipeline</div>
          {steps.map((step, i) => (
            <div key={`${step.id}-${i}`} className={`live-step ${step.status}`}>
              <span className={`live-step-icon ${step.status}`}>
                {step.status === 'running' && <span className="step-spinner" />}
                {step.status === 'done' && '✓'}
                {step.status === 'warn' && '!'}
                {step.status === 'error' && '✗'}
                {step.status === 'retry' && '↻'}
              </span>
              <div className="live-step-body">
                <div className="live-step-label">{step.label}</div>
                {step.detail && <div className="live-step-detail">{step.detail}</div>}
                {step.error && <div className="live-step-error">{step.error}</div>}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function createProgressState() {
  return { steps: [], planSteps: [], status: 'Starting…', tools: {}, toolSeq: 0 }
}

function applyStreamEvent(progress, event) {
  const next = {
    steps: [...progress.steps],
    planSteps: [...progress.planSteps],
    status: progress.status,
    tools: { ...progress.tools },
    toolSeq: progress.toolSeq || 0,
  }

  const upsertNode = (node, label, status, detail) => {
    const id = `node-${node}`
    const idx = next.steps.findIndex(s => s.id === id)
    const prev = idx >= 0 ? next.steps[idx] : null
    const entry = {
      id,
      kind: 'node',
      node,
      label: label || prev?.label || node,
      status,
      detail: detail || prev?.detail,
    }
    if (idx >= 0) next.steps[idx] = entry
    else next.steps.push(entry)
  }

  switch (event.type) {
    case 'status':
      next.status = event.message
      break
    case 'cache_hit':
      next.status = event.message || 'Served from cache'
      next.steps.push({
        id: 'cache-hit',
        kind: 'cache',
        label: 'Cache hit',
        status: 'done',
        detail: event.cache_match === 'semantic' && event.cache_similarity != null
          ? `Semantic match (${Math.round(event.cache_similarity * 100)}%)`
          : 'Exact match',
      })
      break
    case 'node_start':
      upsertNode(event.node, event.label || event.node, 'running', event.message)
      next.status = event.message || event.label
      break
    case 'node_done':
      upsertNode(event.node, event.label || event.node, event.status || 'done', event.message)
      next.status = event.message || next.status
      break
    case 'plan':
      next.planSteps = event.plan_steps || []
      if (event.tools?.length) {
        next.status = `Plan ready — ${event.tools.length} tool(s): ${event.tools.join(', ')}`
      }
      break
    case 'tool_start': {
      const id = `tool-${event.tool}-${next.toolSeq++}`
      next.tools[event.tool] = { status: 'running', args: event.args, id }
      const argText = event.args
        ? Object.entries(event.args).map(([k, v]) => `${k}: ${v}`).join(', ')
        : undefined
      next.steps.push({
        id,
        kind: 'tool',
        label: event.tool,
        status: 'running',
        detail: argText,
      })
      next.status = `Running ${event.tool}…`
      break
    }
    case 'tool_done': {
      const toolMeta = Object.values(next.tools).find(t => t.status === 'running')
      const id = toolMeta?.id || `tool-${event.tool}`
      const idx = next.steps.findIndex(s => s.id === id)
      const entry = {
        id,
        kind: 'tool',
        label: event.tool,
        status: event.success ? 'done' : 'error',
        detail: event.success ? (event.has_chart ? 'Chart data ready' : 'Complete') : undefined,
        error: event.error,
      }
      if (idx >= 0) next.steps[idx] = { ...next.steps[idx], ...entry }
      else next.steps.push(entry)
      next.tools[event.tool] = { status: event.success ? 'done' : 'error' }
      next.status = event.success ? `${event.tool} complete` : `${event.tool} failed`
      break
    }
    case 'retry':
      next.steps.push({
        id: `retry-${event.attempt}`,
        kind: 'retry',
        label: `Retry attempt ${event.attempt}`,
        status: 'retry',
        detail: event.message,
      })
      next.status = event.message
      break
    case 'critic':
      next.steps.push({
        id: 'critic-result',
        kind: 'critic',
        label: 'Fact check',
        status: event.passed ? 'done' : 'warn',
        detail: event.verdict,
      })
      break
    default:
      break
  }
  return next
}

async function consumeChatStream(response, onEvent) {
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalResult = null

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() || ''
    for (const part of parts) {
      const line = part.split('\n').find(l => l.startsWith('data: '))
      if (!line) continue
      const event = JSON.parse(line.slice(6))
      onEvent(event)
      if (event.type === 'done') finalResult = event
    }
  }

  if (buffer.trim()) {
    const line = buffer.split('\n').find(l => l.startsWith('data: '))
    if (line) {
      const event = JSON.parse(line.slice(6))
      onEvent(event)
      if (event.type === 'done') finalResult = event
    }
  }
  return finalResult
}

function riskClass(score) {
  if (score >= 0.6) return 'high'
  if (score >= 0.35) return 'med'
  return 'low'
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options)
  if (res.status === 429) {
    const data = await res.json().catch(() => ({}))
    const wait = data.retry_after_seconds || parseInt(res.headers.get('Retry-After') || '30', 10)
    throw new Error(`Rate limit reached. Try again in ${wait} seconds.`)
  }
  return res
}

export default function App() {
  const [activeTab, setActiveTab] = useState('chat')
  const [messages, setMessages] = useState([{
    role: 'assistant',
    text: 'Welcome. Ask about churn risk, customer segments, revenue exposure, or score a new prospect without a customer ID.',
    verified: true,
    tools_used: [],
  }])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [backendOk, setBackendOk] = useState(null)
  const messagesEndRef = useRef(null)

  const [simMode, setSimMode] = useState('existing')
  const [selectedCustomer, setSelectedCustomer] = useState('7590-VHVEG')
  const [whatIfContract, setWhatIfContract] = useState('Two year')
  const [whatIfTechSupport, setWhatIfTechSupport] = useState('Yes')
  const [whatIfOnlineSecurity, setWhatIfOnlineSecurity] = useState('Yes')
  const [whatIfPayment, setWhatIfPayment] = useState('Credit card (automatic)')
  const [newContract, setNewContract] = useState('Month-to-month')
  const [newInternet, setNewInternet] = useState('Fiber optic')
  const [newPayment, setNewPayment] = useState('Electronic check')
  const [newTechSupport, setNewTechSupport] = useState('No')
  const [newOnlineSecurity, setNewOnlineSecurity] = useState('No')
  const [newPaperless, setNewPaperless] = useState('Yes')
  const [newCharges, setNewCharges] = useState('70')
  const [newTenure, setNewTenure] = useState('0')
  const [newSenior, setNewSenior] = useState('0')
  const [simResult, setSimResult] = useState(null)
  const [simLoading, setSimLoading] = useState(false)
  const [simError, setSimError] = useState('')
  const [datasetMeta, setDatasetMeta] = useState(null)

  const currentNav = NAV.find(n => n.id === activeTab) || NAV[0]

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then(r => r.json())
      .then(d => setBackendOk(d.status === 'ok'))
      .catch(() => setBackendOk(false))
    fetch(`${API_BASE}/api/dataset/summary`)
      .then(r => r.json())
      .then(setDatasetMeta)
      .catch(() => {})
  }, [])

  const sendMessage = async (customPrompt) => {
    const textToSend = customPrompt || input
    if (!textToSend.trim() || loading) return
    setMessages(prev => [...prev, { role: 'user', text: textToSend }])
    if (!customPrompt) setInput('')
    setLoading(true)

    const streamMsgId = Date.now()
    setMessages(prev => [...prev, {
      id: streamMsgId,
      role: 'assistant',
      streaming: true,
      progress: createProgressState(),
    }])

    const updateProgress = (event) => {
      setMessages(prev => prev.map(msg =>
        msg.id === streamMsgId
          ? { ...msg, progress: applyStreamEvent(msg.progress || createProgressState(), event) }
          : msg
      ))
    }

    try {
      const response = await apiFetch(`${API_BASE}/api/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: textToSend }),
      })
      if (!response.ok) throw new Error(`Request failed (${response.status})`)

      const data = await consumeChatStream(response, updateProgress)
      if (!data?.answer) throw new Error('Stream ended without a response')

      setMessages(prev => prev.map(msg =>
        msg.id === streamMsgId
          ? {
              role: 'assistant',
              text: data.answer,
              plan_steps: data.plan_steps,
              critic_report: data.critic_report,
              verified: data.verified,
              chart_data: data.chart_data,
              tools_used: data.tools_used || [],
              cached: Boolean(data.cached),
              cache_match: data.cache_match || null,
              cache_similarity: data.cache_similarity ?? null,
              matched_question: data.matched_question || null,
            }
          : msg
      ))
    } catch (err) {
      setMessages(prev => prev.filter(msg => msg.id !== streamMsgId).concat([{
        role: 'assistant',
        text: `**Error:** ${err.message}`,
        verified: false,
      }]))
    } finally {
      setLoading(false)
    }
  }

  const runWhatIfSimulation = async () => {
    setSimLoading(true); setSimError('')
    try {
      const response = await apiFetch(`${API_BASE}/api/predict/whatif`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          customer_id: selectedCustomer,
          overrides: { Contract: whatIfContract, TechSupport: whatIfTechSupport, OnlineSecurity: whatIfOnlineSecurity, PaymentMethod: whatIfPayment },
        }),
      })
      const data = await response.json()
      if (!response.ok) { setSimResult(null); setSimError(data.detail || 'Simulation failed.'); return }
      setSimResult(data)
    } catch (err) { setSimError(err.message) }
    finally { setSimLoading(false) }
  }

  const runNewCustomerScore = async () => {
    setSimLoading(true); setSimError('')
    try {
      const response = await apiFetch(`${API_BASE}/api/predict/hypothetical`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          features: {
            Contract: newContract, InternetService: newInternet, PaymentMethod: newPayment,
            TechSupport: newTechSupport, OnlineSecurity: newOnlineSecurity,
            PaperlessBilling: newPaperless, MonthlyCharges: Number(newCharges) || 0,
            tenure: Number(newTenure) || 0, SeniorCitizen: Number(newSenior) || 0, PhoneService: 'Yes',
          },
        }),
      })
      const data = await response.json()
      if (!response.ok) { setSimResult(null); setSimError(data.detail || 'Could not score profile.'); return }
      setSimResult(data)
    } catch (err) { setSimError(err.message) }
    finally { setSimLoading(false) }
  }

  const switchSimMode = (mode) => { setSimMode(mode); setSimResult(null); setSimError('') }

  const segmentRows = [
    ['Contract', 'Month-to-month'],
    ['Contract', 'Two year'],
    ['InternetService', 'Fiber optic'],
    ['PaymentMethod', 'Electronic check'],
  ]

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <span className="brand-mark">A</span>
          <div>
            <div className="brand-title">Adept Churn Intelligence</div>
            <div className="brand-subtitle">Customer retention analytics platform</div>
          </div>
        </div>
        <div className="top-bar-right">
          <nav className="mobile-nav">
            {NAV.map(item => (
              <button
                key={item.id}
                className={`mobile-nav-btn ${activeTab === item.id ? 'active' : ''}`}
                onClick={() => setActiveTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>
          <div className="status-pill">
            <span className={`status-dot ${backendOk === false ? 'offline' : ''}`} />
            {backendOk === null ? 'Connecting…' : backendOk ? 'API online' : 'API offline'}
          </div>
        </div>
      </header>

      <div className="app-body">
        <aside className="sidebar">
          <div className="sidebar-label">Navigation</div>
          {NAV.map(item => (
            <button
              key={item.id}
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
            >
              <span className="nav-icon">{item.label.charAt(0)}</span>
              {item.label}
            </button>
          ))}
          <div className="sidebar-footer">
            Model-driven analyst with verified tool execution. Rate limits apply to chat and prediction endpoints.
          </div>
        </aside>

        <main className="main-container">
          <div className="page-header">
            <div className="page-title">{currentNav.label}</div>
            <div className="page-desc">{currentNav.desc}</div>
          </div>

          <div className="page-content">
            {activeTab === 'chat' && (
              <div className="chat-panel">
                <div className="messages-area">
                  {messages.map((msg, idx) => (
                    <div key={idx} className={`message-row ${msg.role}`}>
                      <div className="msg-avatar">{msg.role === 'user' ? 'You' : 'AI'}</div>
                      <div className="msg-bubble">
                        {msg.streaming ? (
                          <>
                            <div className="typing-dots"><span /><span /><span /></div>
                            <LiveProcessing progress={msg.progress} />
                          </>
                        ) : (
                          <>
                            <RenderMarkdown content={msg.text} />
                            {msg.chart_data && <InlineChart chart={msg.chart_data} />}
                          </>
                        )}
                        {!msg.streaming && msg.role === 'assistant' && (msg.plan_steps || msg.critic_report) && (
                          <details className="trace-drawer">
                            <summary className="trace-summary">
                              <span>
                                Execution trace
                                {msg.cached && msg.cache_match === 'semantic' && msg.cache_similarity != null
                                  ? ` · semantic cache (${Math.round(msg.cache_similarity * 100)}%)`
                                  : msg.cached ? ' · served from cache' : ''}
                              </span>
                              <span className={
                                msg.cached ? 'badge badge-neutral'
                                  : msg.tools_used?.length === 0 ? 'badge badge-neutral'
                                  : msg.verified ? 'badge badge-success' : 'badge badge-warn'
                              }>
                                {msg.cached
                                  ? (msg.cache_match === 'semantic' ? 'Cached (similar)' : 'Cached')
                                  : msg.tools_used?.length === 0 ? 'No tools' : msg.verified ? 'Verified' : 'Unverified'}
                              </span>
                            </summary>
                            <div className="trace-body">
                              {msg.cached && msg.cache_match === 'semantic' && msg.matched_question && (
                                <div className="trace-step">
                                  Matched prior question: “{msg.matched_question}”
                                </div>
                              )}
                              {msg.plan_steps?.map((step, i) => (
                                <div key={i} className="trace-step">{step}</div>
                              ))}
                              {msg.tools_used?.length > 0 && (
                                <div className="trace-step">Tools: {msg.tools_used.join(', ')}</div>
                              )}
                              {msg.critic_report?.critic_verdict && (
                                <div className="trace-step" style={{ marginTop: 6 }}>{msg.critic_report.critic_verdict}</div>
                              )}
                            </div>
                          </details>
                        )}
                      </div>
                    </div>
                  ))}
                  <div ref={messagesEndRef} />
                </div>

                <div className="suggestions-bar">
                  {PROMPTS.map(p => (
                    <button key={p.label} className="chip" onClick={() => sendMessage(p.query)} disabled={loading}>
                      {p.label}
                    </button>
                  ))}
                </div>

                <div className="input-bar">
                  <input
                    className="chat-input"
                    value={input}
                    onChange={e => setInput(e.target.value)}
                    placeholder="Ask about churn risk, segments, drivers, or score a new customer…"
                    onKeyDown={e => { if (e.key === 'Enter') sendMessage() }}
                    disabled={loading}
                  />
                  <button className="btn-primary" onClick={() => sendMessage()} disabled={loading || !input.trim()}>
                    Send
                  </button>
                </div>
              </div>
            )}

            {activeTab === 'whatif' && (
              <div className="sim-grid">
                <div className="card">
                  <div className="card-title">Configure scenario</div>
                  <div className="card-subtitle">
                    {simMode === 'existing'
                      ? 'Look up a customer in the dataset and project how contract or service changes affect their churn risk.'
                      : 'Score a prospective customer by offer terms alone — no customer ID required.'}
                  </div>

                  <div className="segment-control">
                    <button className={`segment-btn ${simMode === 'existing' ? 'active' : ''}`} onClick={() => switchSimMode('existing')}>
                      Existing customer
                    </button>
                    <button className={`segment-btn ${simMode === 'new' ? 'active' : ''}`} onClick={() => switchSimMode('new')}>
                      New customer
                    </button>
                  </div>

                  {simMode === 'existing' ? (
                    <>
                      <div className="form-group">
                        <label>Customer ID</label>
                        <input className="form-control" value={selectedCustomer} onChange={e => setSelectedCustomer(e.target.value)} placeholder="7590-VHVEG" />
                        <div className="sample-ids">
                          {['7590-VHVEG', '9237-HQITU', '5575-GNVDE'].map(id => (
                            <button key={id} className="btn-secondary" onClick={() => setSelectedCustomer(id)}>{id}</button>
                          ))}
                        </div>
                      </div>
                      <div className="form-group">
                        <label>Hypothetical contract</label>
                        <select className="form-control" value={whatIfContract} onChange={e => setWhatIfContract(e.target.value)}>
                          <option>Month-to-month</option><option>One year</option><option>Two year</option>
                        </select>
                      </div>
                      <div className="form-grid">
                        <div className="form-group">
                          <label>Tech support</label>
                          <select className="form-control" value={whatIfTechSupport} onChange={e => setWhatIfTechSupport(e.target.value)}>
                            <option>Yes</option><option>No</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Online security</label>
                          <select className="form-control" value={whatIfOnlineSecurity} onChange={e => setWhatIfOnlineSecurity(e.target.value)}>
                            <option>Yes</option><option>No</option>
                          </select>
                        </div>
                      </div>
                      <div className="form-group">
                        <label>Payment method</label>
                        <select className="form-control" value={whatIfPayment} onChange={e => setWhatIfPayment(e.target.value)}>
                          <option>Electronic check</option>
                          <option>Credit card (automatic)</option>
                          <option>Bank transfer (automatic)</option>
                          <option>Mailed check</option>
                        </select>
                      </div>
                      <button className="btn-primary" style={{ width: '100%', padding: '10px', marginTop: 4 }} onClick={runWhatIfSimulation} disabled={simLoading}>
                        {simLoading ? 'Running…' : 'Run what-if simulation'}
                      </button>
                    </>
                  ) : (
                    <>
                      <div className="form-grid">
                        <div className="form-group">
                          <label>Contract</label>
                          <select className="form-control" value={newContract} onChange={e => setNewContract(e.target.value)}>
                            <option>Month-to-month</option><option>One year</option><option>Two year</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Internet service</label>
                          <select className="form-control" value={newInternet} onChange={e => setNewInternet(e.target.value)}>
                            <option>Fiber optic</option><option>DSL</option><option>No</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Payment method</label>
                          <select className="form-control" value={newPayment} onChange={e => setNewPayment(e.target.value)}>
                            <option>Electronic check</option>
                            <option>Credit card (automatic)</option>
                            <option>Bank transfer (automatic)</option>
                            <option>Mailed check</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Monthly charges ($)</label>
                          <input className="form-control" type="number" min="0" step="0.01" value={newCharges} onChange={e => setNewCharges(e.target.value)} />
                        </div>
                        <div className="form-group">
                          <label>Tenure (months)</label>
                          <input className="form-control" type="number" min="0" value={newTenure} onChange={e => setNewTenure(e.target.value)} />
                        </div>
                        <div className="form-group">
                          <label>Senior citizen</label>
                          <select className="form-control" value={newSenior} onChange={e => setNewSenior(e.target.value)}>
                            <option value="0">No</option><option value="1">Yes</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Tech support</label>
                          <select className="form-control" value={newTechSupport} onChange={e => setNewTechSupport(e.target.value)}>
                            <option>No</option><option>Yes</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Online security</label>
                          <select className="form-control" value={newOnlineSecurity} onChange={e => setNewOnlineSecurity(e.target.value)}>
                            <option>No</option><option>Yes</option>
                          </select>
                        </div>
                        <div className="form-group">
                          <label>Paperless billing</label>
                          <select className="form-control" value={newPaperless} onChange={e => setNewPaperless(e.target.value)}>
                            <option>Yes</option><option>No</option>
                          </select>
                        </div>
                      </div>
                      <button className="btn-primary" style={{ width: '100%', padding: '10px', marginTop: 4 }} onClick={runNewCustomerScore} disabled={simLoading}>
                        {simLoading ? 'Scoring…' : 'Score new customer'}
                      </button>
                    </>
                  )}
                </div>

                <div className="card">
                  <div className="card-title">{simMode === 'new' ? 'Predicted risk' : 'Simulation result'}</div>
                  <div className="card-subtitle">
                    {simMode === 'new' ? 'Model output for the prospect profile you configured.' : 'Baseline vs projected risk after applying changes.'}
                  </div>

                  {simError && <p className="error-text">{simError}</p>}

                  {!simResult && !simError && (
                    <p className="empty-state">
                      {simMode === 'new'
                        ? 'Configure the offer terms and click "Score new customer".'
                        : 'Enter a customer ID and run the what-if simulation.'}
                    </p>
                  )}

                  {simResult?.is_new_customer && (
                    <>
                      <div className="gauge-row">
                        <div>
                          <div className="gauge-label">Predicted churn risk</div>
                          <div className={`gauge-value ${riskClass(simResult.risk_score)}`}>{simResult.risk_percentage}</div>
                          <div className="gauge-meta">{simResult.risk_level} risk · new prospect</div>
                        </div>
                      </div>
                      <div className="detail-section-title">Profile</div>
                      <ul className="detail-list">
                        <li><span>Contract</span><span className="val">{simResult.key_attributes?.Contract}</span></li>
                        <li><span>Internet</span><span className="val">{simResult.key_attributes?.InternetService}</span></li>
                        <li><span>Tenure</span><span className="val">{simResult.key_attributes?.tenure} mo</span></li>
                        <li><span>Monthly charges</span><span className="val">${simResult.key_attributes?.MonthlyCharges}</span></li>
                        <li><span>Payment</span><span className="val">{simResult.key_attributes?.PaymentMethod}</span></li>
                        <li><span>Tech support</span><span className="val">{simResult.key_attributes?.TechSupport}</span></li>
                      </ul>
                      {simResult.top_risk_drivers?.length > 0 && (
                        <>
                          <div className="detail-section-title">Top risk drivers</div>
                          <ul className="detail-list">
                            {simResult.top_risk_drivers.map(d => (
                              <li key={d.factor}><span>{d.factor}</span><span className="val">+{d.impact_weight}</span></li>
                            ))}
                          </ul>
                        </>
                      )}
                      {simResult.imputed_fields?.length > 0 && (
                        <p className="impute-note">Defaults applied: {simResult.imputed_fields.join(', ')}</p>
                      )}
                    </>
                  )}

                  {simResult && !simResult.is_new_customer && (
                    <>
                      <div className="gauge-row">
                        <div>
                          <div className="gauge-label">Baseline</div>
                          <div className={`gauge-value ${riskClass(simResult.risk_score)}`}>{simResult.risk_percentage}</div>
                          <div className="gauge-meta">{simResult.risk_level}</div>
                        </div>
                        <div className="gauge-arrow">→</div>
                        <div>
                          <div className="gauge-label">Projected</div>
                          <div className={`gauge-value ${riskClass(simResult.what_if_simulation?.projected_risk_score || 0)}`}>
                            {simResult.what_if_simulation?.projected_risk_percentage}
                          </div>
                          <div className="gauge-meta">{simResult.what_if_simulation?.projected_risk_level}</div>
                        </div>
                      </div>
                      {simResult.what_if_simulation && (
                        <div className={`delta-banner ${simResult.what_if_simulation.risk_delta < 0 ? 'positive' : 'negative'}`}>
                          Net change: {simResult.what_if_simulation.risk_delta_percentage_points}
                          {' '}({simResult.what_if_simulation.retention_impact})
                        </div>
                      )}
                      <div className="detail-section-title">Customer profile</div>
                      <ul className="detail-list">
                        <li><span>ID</span><span className="val">{simResult.customer_id}</span></li>
                        <li><span>Contract</span><span className="val">{simResult.key_attributes?.Contract}</span></li>
                        <li><span>Tenure</span><span className="val">{simResult.key_attributes?.tenure} mo</span></li>
                        <li><span>Monthly charges</span><span className="val">${simResult.key_attributes?.MonthlyCharges}</span></li>
                        <li><span>Payment</span><span className="val">{simResult.key_attributes?.PaymentMethod}</span></li>
                      </ul>
                    </>
                  )}
                </div>
              </div>
            )}

            {activeTab === 'dataset' && (
              <>
                <div className="stats-grid">
                  <div className="stat-card">
                    <div className="stat-label">Total customers</div>
                    <div className="stat-value brand">{datasetMeta?.total_records?.toLocaleString() || '7,043'}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Churn rate</div>
                    <div className="stat-value danger">
                      {datasetMeta ? `${(datasetMeta.churn_rate * 100).toFixed(1)}%` : '26.5%'}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Churned customers</div>
                    <div className="stat-value warning">{datasetMeta?.total_churned?.toLocaleString() || '1,869'}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Features tracked</div>
                    <div className="stat-value">{datasetMeta?.total_columns || '21'}</div>
                  </div>
                </div>

                <div className="card">
                  <div className="card-title">Segment churn rates</div>
                  <div className="card-subtitle">Churn rate by key customer segments from the training dataset.</div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Feature</th><th>Segment</th><th>Churn rate</th><th>Classification</th>
                      </tr>
                    </thead>
                    <tbody>
                      {segmentRows.map(([feature, value]) => {
                        const rate = datasetMeta?.categorical_stats?.[feature]?.churn_breakdown?.[value]?.churn_rate
                        const pct = rate != null ? `${(rate * 100).toFixed(1)}%` : '—'
                        const high = rate != null && rate >= 0.3
                        return (
                          <tr key={`${feature}-${value}`}>
                            <td>{feature}</td>
                            <td>{value}</td>
                            <td className={high ? 'rate-high' : 'rate-low'}>{pct}</td>
                            <td>
                              <span className={high ? 'badge badge-warn' : 'badge badge-success'}>
                                {high ? 'High risk' : 'Protected'}
                              </span>
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </main>
      </div>
    </div>
  )
}
