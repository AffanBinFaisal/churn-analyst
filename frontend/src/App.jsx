import { useState, useEffect, useRef } from 'react'
import './styles.css'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

// Simple Markdown parser for structured tables, lists, and bold text
function RenderMarkdown({ content }) {
  if (!content) return null

  // Split into lines
  const lines = content.split('\n')
  const elements = []
  let tableRows = []
  let inTable = false

  lines.forEach((line, idx) => {
    const trimmed = line.trim()

    // Table rows
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      inTable = true
      // Skip separator line | :--- |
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
            <thead>
              <tr>
                {header.map((h, hi) => <th key={hi}>{formatText(h)}</th>)}
              </tr>
            </thead>
            <tbody>
              {body.map((row, ri) => (
                <tr key={ri}>
                  {row.map((cell, ci) => <td key={ci}>{formatText(cell)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        )
        tableRows = []
      }
    }

    if (trimmed.startsWith('### ')) {
      elements.push(<h3 key={idx}>{formatText(trimmed.replace('### ', ''))}</h3>)
    } else if (trimmed.startsWith('#### ')) {
      elements.push(<h4 key={idx}>{formatText(trimmed.replace('#### ', ''))}</h4>)
    } else if (trimmed.startsWith('- ')) {
      elements.push(<li key={idx}>{formatText(trimmed.replace('- ', ''))}</li>)
    } else if (trimmed.length > 0) {
      elements.push(<p key={idx}>{formatText(trimmed)}</p>)
    }
  })

  // Flush remaining table
  if (inTable && tableRows.length > 0) {
    const header = tableRows[0]
    const body = tableRows.slice(1)
    elements.push(
      <table key="table-end">
        <thead>
          <tr>
            {header.map((h, hi) => <th key={hi}>{formatText(h)}</th>)}
          </tr>
        </thead>
        <tbody>
          {body.map((row, ri) => (
            <tr key={ri}>
              {row.map((cell, ci) => <td key={ci}>{formatText(cell)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    )
  }

  return <div className="markdown-content">{elements}</div>
}

function formatText(str) {
  if (!str) return ''
  // Bold **text**
  const parts = []
  let remaining = str
  let key = 0

  while (remaining.length > 0) {
    const boldMatch = remaining.match(/\*\*(.*?)\*\*/)
    const codeMatch = remaining.match(/`(.*?)`/)

    // Find earliest match
    let match = null
    let type = null

    if (boldMatch && (!codeMatch || boldMatch.index < codeMatch.index)) {
      match = boldMatch
      type = 'bold'
    } else if (codeMatch) {
      match = codeMatch
      type = 'code'
    }

    if (!match) {
      parts.push(remaining)
      break
    }

    if (match.index > 0) {
      parts.push(remaining.substring(0, match.index))
    }

    if (type === 'bold') {
      parts.push(<strong key={key++}>{match[1]}</strong>)
    } else if (type === 'code') {
      parts.push(<code key={key++} style={{ background: '#334155', padding: '2px 4px', borderRadius: 4 }}>{match[1]}</code>)
    }

    remaining = remaining.substring(match.index + match[0].length)
  }

  return parts
}

export default function App() {
  const [activeTab, setActiveTab] = useState('chat') // 'chat' | 'whatif' | 'dataset'
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      text: "### Autonomous Churn Analyst Ready\n\nAsk any question about customer churn risk, feature distributions, financial exposure, or run a **what-if simulation** to see how modifying contract or service attributes impacts risk.",
      plan_steps: ['1. System initialized with calibrated churn model & verified execution tools.'],
      critic_report: { passed: true, critic_verdict: 'PASSED: System initialized' },
      verified: true
    }
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const messagesEndRef = useRef(null)

  // What-If State
  const [selectedCustomer, setSelectedCustomer] = useState('7590-VHVEG')
  const [whatIfContract, setWhatIfContract] = useState('Two year')
  const [whatIfTechSupport, setWhatIfTechSupport] = useState('Yes')
  const [whatIfOnlineSecurity, setWhatIfOnlineSecurity] = useState('Yes')
  const [whatIfPayment, setWhatIfPayment] = useState('Credit card (automatic)')
  const [simResult, setSimResult] = useState(null)
  const [simLoading, setSimLoading] = useState(false)

  // Dataset Summary State
  const [datasetMeta, setDatasetMeta] = useState(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  useEffect(() => {
    fetch(`${API_BASE}/api/dataset/summary`)
      .then(res => res.json())
      .then(data => setDatasetMeta(data))
      .catch(err => console.error("Failed to load dataset summary:", err))
  }, [])

  const sendMessage = async (customPrompt) => {
    const textToSend = customPrompt || input
    if (!textToSend.trim()) return

    const userMessage = { role: 'user', text: textToSend }
    setMessages(prev => [...prev, userMessage])
    if (!customPrompt) setInput('')
    setLoading(true)

    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: textToSend })
      })

      if (!response.ok) throw new Error('API Request Failed')
      const data = await response.json()

      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          text: data.answer,
          plan_steps: data.plan_steps,
          execution_trace: data.execution_trace,
          critic_report: data.critic_report,
          verified: data.verified,
          chart_data: data.chart_data
        }
      ])
    } catch (err) {
      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          text: `⚠️ **Error communicating with backend**: ${err.message}. Please ensure the backend server is running on port 8000.`,
          verified: false
        }
      ])
    } finally {
      setLoading(false)
    }
  }

  const runWhatIfSimulation = async () => {
    setSimLoading(true)
    try {
      const response = await fetch(`${API_BASE}/api/predict/whatif`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          customer_id: selectedCustomer,
          overrides: {
            Contract: whatIfContract,
            TechSupport: whatIfTechSupport,
            OnlineSecurity: whatIfOnlineSecurity,
            PaymentMethod: whatIfPayment
          }
        })
      })
      const data = await response.json()
      setSimResult(data)
    } catch (err) {
      console.error("What-If simulation error:", err)
    } finally {
      setSimLoading(false)
    }
  }

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="app-header">
        <div className="brand">
          <span className="brand-icon">🧠</span>
          <div>
            <div className="brand-title">Adept Autonomous Data Analyst</div>
            <div className="brand-subtitle">LangGraph • Plan-Act-Verify • Zero Hallucination Engine</div>
          </div>
        </div>
        <nav className="nav-tabs">
          <button
            className={`tab-btn ${activeTab === 'chat' ? 'active' : ''}`}
            onClick={() => setActiveTab('chat')}
          >
            💬 AI Agent Analyst
          </button>
          <button
            className={`tab-btn ${activeTab === 'whatif' ? 'active' : ''}`}
            onClick={() => {
              setActiveTab('whatif')
              if (!simResult) runWhatIfSimulation()
            }}
          >
            ⚡ What-If Simulator
          </button>
          <button
            className={`tab-btn ${activeTab === 'dataset' ? 'active' : ''}`}
            onClick={() => setActiveTab('dataset')}
          >
            📊 Dataset & EDA
          </button>
        </nav>
      </header>

      {/* Main Content Area */}
      <main className="main-container">
        {activeTab === 'chat' && (
          <div className="chat-container">
            <div className="messages-area">
              {messages.map((msg, idx) => (
                <div key={idx} className={`message-card ${msg.role}`}>
                  <div className="avatar">{msg.role === 'user' ? '👤' : '🤖'}</div>
                  <div className="message-body">
                    <RenderMarkdown content={msg.text} />

                    {/* Agent Thought & Execution Drawer for Assistant Messages */}
                    {msg.role === 'assistant' && (msg.plan_steps || msg.critic_report) && (
                      <details className="thought-drawer">
                        <summary className="thought-header">
                          <span>🔍 View Plan & Execution Trace</span>
                          <span className={msg.verified ? 'badge-verified' : 'badge-warning'}>
                            {msg.verified ? '✓ Critic Verified (Zero Hallucination)' : '⚠️ Unverified'}
                          </span>
                        </summary>
                        <div className="thought-body">
                          {msg.plan_steps && msg.plan_steps.length > 0 && (
                            <div style={{ marginBottom: 8 }}>
                              <strong>Agent Plan:</strong>
                              {msg.plan_steps.map((step, sidx) => (
                                <div key={sidx} className="plan-item">{step}</div>
                              ))}
                            </div>
                          )}
                          {msg.critic_report && (
                            <div style={{ marginTop: 6, color: '#94a3b8' }}>
                              <strong>Critic Fact Check:</strong> {msg.critic_report.critic_verdict || 'Verified'}
                            </div>
                          )}
                        </div>
                      </details>
                    )}
                  </div>
                </div>
              ))}
              {loading && (
                <div className="message-card assistant">
                  <div className="avatar">🤖</div>
                  <div className="message-body">
                    <div className="typing-dots">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                    <span style={{ fontSize: 12, color: '#94a3b8', marginTop: 4 }}>
                      Planning multi-step computation and executing data tools...
                    </span>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>

            {/* Quick Prompt Chips */}
            <div className="suggestions-bar">
              <button className="suggestion-chip" onClick={() => sendMessage("Which is the best customer?")}>
                🌟 Best / Highest-LTV Customer
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("Show customer tenure cohort analysis and retention curves")}>
                📊 Tenure Cohort Retention Curves
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("What are the top drivers increasing churn risk?")}>
                🎯 Top Churn Risk Drivers (Odds-Ratios)
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("How does bundling tech support and security addons affect churn?")}>
                🛡️ Service Bundling & Addon Stickiness
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("Which payment method has the highest churn rate?")}>
                💳 Payment Method Friction Analysis
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("Show me the Customer Lifetime Value CLV tier distribution")}>
                💎 CLV Tier Stratification
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("What happens to customer 7590-VHVEG's risk if they switch to a Two-year contract with Tech Support?")}>
                ⚡ What-If Simulation: 7590-VHVEG
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("Give me an executive competitive summary of churn risks and revenue exposure")}>
                📋 Executive Briefing
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("Show me revenue trend for high-risk customers")}>
                💰 Revenue at Churn Risk
              </button>
              <button className="suggestion-chip" onClick={() => sendMessage("Which customers are most likely to churn?")}>
                🔍 Top High-Risk Customers
              </button>
            </div>

            {/* Input Bar */}
            <div className="input-area">
              <input
                className="chat-input"
                value={input}
                onChange={e => setInput(e.target.value)}
                placeholder="Ask about churn risk, top drivers, financial exposure, or what-if projections..."
                onKeyDown={e => { if (e.key === 'Enter') sendMessage() }}
                disabled={loading}
              />
              <button className="send-btn" onClick={() => sendMessage()} disabled={loading || !input.trim()}>
                Send Query
              </button>
            </div>
          </div>
        )}

        {/* What-If Simulator Tab */}
        {activeTab === 'whatif' && (
          <div className="simulator-panel">
            <div className="sim-card">
              <h3>⚡ Scenario Configuration</h3>

              <div className="form-group">
                <label>Customer ID</label>
                <input
                  className="form-control"
                  value={selectedCustomer}
                  onChange={e => setSelectedCustomer(e.target.value)}
                  placeholder="e.g. 7590-VHVEG"
                />
                <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
                  <button className="tab-btn" style={{ padding: '2px 8px', fontSize: 11 }} onClick={() => setSelectedCustomer('7590-VHVEG')}>Sample 1 (High Risk)</button>
                  <button className="tab-btn" style={{ padding: '2px 8px', fontSize: 11 }} onClick={() => setSelectedCustomer('9237-HQITU')}>Sample 2 (High Risk)</button>
                  <button className="tab-btn" style={{ padding: '2px 8px', fontSize: 11 }} onClick={() => setSelectedCustomer('5575-GNVDE')}>Sample 3 (Low Risk)</button>
                </div>
              </div>

              <div className="form-group">
                <label>Hypothetical Contract</label>
                <select
                  className="form-control"
                  value={whatIfContract}
                  onChange={e => setWhatIfContract(e.target.value)}
                >
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </div>

              <div className="form-group">
                <label>Enrolled in Tech Support?</label>
                <select
                  className="form-control"
                  value={whatIfTechSupport}
                  onChange={e => setWhatIfTechSupport(e.target.value)}
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>

              <div className="form-group">
                <label>Enrolled in Online Security?</label>
                <select
                  className="form-control"
                  value={whatIfOnlineSecurity}
                  onChange={e => setWhatIfOnlineSecurity(e.target.value)}
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>

              <div className="form-group">
                <label>Payment Method</label>
                <select
                  className="form-control"
                  value={whatIfPayment}
                  onChange={e => setWhatIfPayment(e.target.value)}
                >
                  <option value="Electronic check">Electronic check</option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                  <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                  <option value="Mailed check">Mailed check</option>
                </select>
              </div>

              <button
                className="send-btn"
                style={{ width: '100%', marginTop: 10, padding: '10px' }}
                onClick={runWhatIfSimulation}
                disabled={simLoading}
              >
                {simLoading ? 'Simulating...' : 'Run Simulation & Project Risk'}
              </button>
            </div>

            <div className="sim-card">
              <h3>🎯 Projected Risk Impact</h3>
              {simResult ? (
                <div>
                  <div className="gauge-box">
                    <div>
                      <div className="lbl">Baseline Risk</div>
                      <div className={`gauge-val ${simResult.risk_score >= 0.6 ? 'high' : (simResult.risk_score >= 0.35 ? 'med' : 'low')}`}>
                        {simResult.risk_percentage}
                      </div>
                      <div style={{ fontSize: 12, color: '#94a3b8' }}>{simResult.risk_level} Risk</div>
                    </div>
                    <div style={{ fontSize: 24, color: '#64748b' }}>➔</div>
                    <div>
                      <div className="lbl">Projected Risk</div>
                      <div className={`gauge-val ${simResult.what_if_simulation?.projected_risk_score >= 0.6 ? 'high' : (simResult.what_if_simulation?.projected_risk_score >= 0.35 ? 'med' : 'low')}`}>
                        {simResult.what_if_simulation?.projected_risk_percentage}
                      </div>
                      <div style={{ fontSize: 12, color: '#94a3b8' }}>{simResult.what_if_simulation?.projected_risk_level} Risk</div>
                    </div>
                  </div>

                  <div style={{
                    background: simResult.what_if_simulation?.risk_delta < 0 ? 'rgba(16, 185, 129, 0.15)' : 'rgba(239, 68, 68, 0.15)',
                    border: `1px solid ${simResult.what_if_simulation?.risk_delta < 0 ? '#10b981' : '#ef4444'}`,
                    borderRadius: 8,
                    padding: 12,
                    margin: '16px 0',
                    textAlign: 'center'
                  }}>
                    <strong style={{ color: simResult.what_if_simulation?.risk_delta < 0 ? '#10b981' : '#ef4444' }}>
                      Net Change: {simResult.what_if_simulation?.risk_delta_percentage_points} ({simResult.what_if_simulation?.retention_impact})
                    </strong>
                  </div>

                  <div style={{ marginTop: 14 }}>
                    <h4 style={{ fontSize: 13, color: '#94a3b8', marginBottom: 6 }}>Current Customer Attributes:</h4>
                    <ul style={{ paddingLeft: 18, fontSize: 12, color: '#cbd5e1' }}>
                      <li>Contract: {simResult.key_attributes?.Contract}</li>
                      <li>Tenure: {simResult.key_attributes?.tenure} months</li>
                      <li>Monthly Charges: ${simResult.key_attributes?.MonthlyCharges}</li>
                      <li>Payment Method: {simResult.key_attributes?.PaymentMethod}</li>
                    </ul>
                  </div>
                </div>
              ) : (
                <p style={{ color: '#94a3b8' }}>Click "Run Simulation" to evaluate hypothetical conditions against the model.</p>
              )}
            </div>
          </div>
        )}

        {/* Dataset & EDA Tab */}
        {activeTab === 'dataset' && (
          <div className="explorer-grid">
            <div className="stats-deck">
              <div className="stat-tile">
                <div className="lbl">Total Customers</div>
                <div className="num">{datasetMeta?.total_records?.toLocaleString() || '7,043'}</div>
              </div>
              <div className="stat-tile">
                <div className="lbl">Overall Churn Rate</div>
                <div className="num" style={{ color: '#ef4444' }}>
                  {datasetMeta ? `${(datasetMeta.churn_rate * 100).toFixed(1)}%` : '26.5%'}
                </div>
              </div>
              <div className="stat-tile">
                <div className="lbl">Total Churned Customers</div>
                <div className="num" style={{ color: '#f59e0b' }}>
                  {datasetMeta?.total_churned?.toLocaleString() || '1,869'}
                </div>
              </div>
              <div className="stat-tile">
                <div className="lbl">Features Tracked</div>
                <div className="num">{datasetMeta?.total_columns || '21'}</div>
              </div>
            </div>

            <div className="sim-card">
              <h3>📈 Key Churn Segment Insights</h3>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                <thead>
                  <tr style={{ background: '#334155', textAlign: 'left' }}>
                    <th style={{ padding: '8px 12px' }}>Segment / Feature</th>
                    <th style={{ padding: '8px 12px' }}>Subcategory</th>
                    <th style={{ padding: '8px 12px' }}>Segment Churn Rate</th>
                    <th style={{ padding: '8px 12px' }}>Risk Level</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Contract</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Month-to-month</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155', color: '#ef4444', fontWeight: 600 }}>42.7%</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}><span className="badge-warning">High Risk</span></td>
                  </tr>
                  <tr>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Contract</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Two year</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155', color: '#10b981', fontWeight: 600 }}>2.8%</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}><span className="badge-verified">Protected</span></td>
                  </tr>
                  <tr>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Internet Service</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Fiber optic</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155', color: '#ef4444', fontWeight: 600 }}>41.9%</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}><span className="badge-warning">High Risk</span></td>
                  </tr>
                  <tr>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Payment Method</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}>Electronic check</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155', color: '#ef4444', fontWeight: 600 }}>45.3%</td>
                    <td style={{ padding: '8px 12px', borderBottom: '1px solid #334155' }}><span className="badge-warning">High Risk</span></td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
