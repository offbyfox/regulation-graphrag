// DOM 요소
const chatContainer = document.getElementById('chatContainer');
const questionInput = document.getElementById('questionInput');
const sendBtn = document.getElementById('sendBtn');
const charCount = document.getElementById('charCount');

// 상태 관리
let isProcessing = false;

// 초기화
document.addEventListener('DOMContentLoaded', () => {
    questionInput.addEventListener('input', handleInput);
    questionInput.addEventListener('keydown', handleKeyDown);
});

// 입력 핸들러
function handleInput() {
    const length = questionInput.value.length;
    charCount.textContent = length;

    // 자동 높이 조절
    questionInput.style.height = 'auto';
    questionInput.style.height = Math.min(questionInput.scrollHeight, 120) + 'px';
}

// 키보드 이벤트
function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendQuestion();
    }
}

// 예시 질문 클릭
function setQuestion(question) {
    questionInput.value = question;
    handleInput();
    questionInput.focus();
}

// 질문 전송
async function sendQuestion() {
    const question = questionInput.value.trim();

    if (!question || isProcessing) {
        return;
    }

    // 환영 메시지 제거
    const welcomeMsg = document.querySelector('.welcome-message');
    if (welcomeMsg) {
        welcomeMsg.remove();
    }

    // UI 업데이트
    isProcessing = true;
    sendBtn.disabled = true;

    // 사용자 메시지 표시
    addMessage('user', question);

    // 입력 초기화
    questionInput.value = '';
    handleInput();

    // 로딩 메시지
    const loadingId = addLoadingMessage();

    try {
        // API 호출
        const startTime = Date.now();
        const response = await fetch('/api/v1/query', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ query: question })
        });

        const elapsed = (Date.now() - startTime) / 1000;

        if (!response.ok) {
            throw new Error(`서버 오류: ${response.status}`);
        }

        const data = await response.json();

        // 로딩 제거
        removeLoadingMessage(loadingId);

        // 답변 표시
        if (data.success && data.answer) {
            const answer = data.generation?.formatted_response ||
                          data.answer ||
                          '답변을 생성할 수 없습니다.';

            addMessage('assistant', answer, {
                elapsed: elapsed,
                metrics: data.metrics,
                cited_articles: data.generation?.cited_articles || []
            });
        } else {
            addMessage('assistant', `⚠️ 오류가 발생했습니다: ${data.error || '알 수 없는 오류'}`);
        }

    } catch (error) {
        console.error('API 호출 오류:', error);
        removeLoadingMessage(loadingId);
        addMessage('assistant', `❌ 오류가 발생했습니다: ${error.message}`);
    } finally {
        isProcessing = false;
        sendBtn.disabled = false;
        questionInput.focus();
    }
}

// 메시지 추가
function addMessage(role, content, metadata = null) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}-message`;

    const icon = role === 'user' ? '👤' : '🤖';

    let html = `
        <div class="message-wrapper">
            <div class="message-icon ${role}-icon">${icon}</div>
            <div class="message-content">
    `;

    if (role === 'assistant') {
        // Markdown 스타일 렌더링
        html += formatMarkdown(content);

        // 메트릭 추가
        if (metadata) {
            html += '<div class="metrics">';
            html += '<div class="metrics-title">⚡ 성능 정보</div>';
            html += '<div class="metrics-grid">';

            if (metadata.elapsed) {
                html += `
                    <div class="metric-item">
                        <span class="metric-label">총 시간</span>
                        <span class="metric-value">${metadata.elapsed.toFixed(2)}초</span>
                    </div>
                `;
            }

            if (metadata.metrics) {
                const m = metadata.metrics;
                if (m.query_analysis_ms) {
                    html += `
                        <div class="metric-item">
                            <span class="metric-label">질문 분석</span>
                            <span class="metric-value">${(m.query_analysis_ms / 1000).toFixed(2)}초</span>
                        </div>
                    `;
                }
                if (m.retrieval_ms) {
                    html += `
                        <div class="metric-item">
                            <span class="metric-label">검색</span>
                            <span class="metric-value">${(m.retrieval_ms / 1000).toFixed(2)}초</span>
                        </div>
                    `;
                }
                if (m.generation_ms) {
                    html += `
                        <div class="metric-item">
                            <span class="metric-label">답변 생성</span>
                            <span class="metric-value">${(m.generation_ms / 1000).toFixed(2)}초</span>
                        </div>
                    `;
                }
            }

            if (metadata.cited_articles && metadata.cited_articles.length > 0) {
                html += `
                    <div class="metric-item" style="grid-column: 1 / -1;">
                        <span class="metric-label">참조 조문</span>
                        <span class="metric-value">${metadata.cited_articles.join(', ')}</span>
                    </div>
                `;
            }

            html += '</div></div>';
        }
    } else {
        html += escapeHtml(content);
    }

    html += '</div></div>';
    messageDiv.innerHTML = html;

    chatContainer.appendChild(messageDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// 로딩 메시지
function addLoadingMessage() {
    const loadingDiv = document.createElement('div');
    const loadingId = 'loading-' + Date.now();
    loadingDiv.id = loadingId;
    loadingDiv.className = 'message assistant-message';
    loadingDiv.innerHTML = `
        <div class="message-wrapper">
            <div class="message-icon assistant-icon">🤖</div>
            <div class="message-content">
                <div class="loading-message">
                    <span>답변 생성 중</span>
                    <div class="loading-dots">
                        <span></span>
                        <span></span>
                        <span></span>
                    </div>
                </div>
            </div>
        </div>
    `;

    chatContainer.appendChild(loadingDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    return loadingId;
}

function removeLoadingMessage(loadingId) {
    const loadingDiv = document.getElementById(loadingId);
    if (loadingDiv) {
        loadingDiv.remove();
    }
}

// Markdown 포맷팅 (marked.js 사용)
function formatMarkdown(text) {
    // marked.js 설정
    if (typeof marked !== 'undefined') {
        marked.setOptions({
            breaks: true,  // 줄바꿈 유지
            gfm: true,     // GitHub Flavored Markdown
            tables: true,  // 테이블 지원
            headerIds: true,
            mangle: false,
            sanitize: false
        });

        // 조문 링크 처리 (제X조 → 하이퍼링크)
        text = text.replace(/\*\*학칙\s+(제\d+조(?:의\d+)?)\*\*/g, '**학칙 [$1](#article-$1)**');
        text = text.replace(/\(학칙\s+(제\d+조(?:의\d+)?)\)/g, '(**학칙 [$1](#article-$1)**)');
        text = text.replace(/학칙\s+(제\d+조(?:의\d+)?)/g, '학칙 [$1](#article-$1)');

        return marked.parse(text);
    }

    // marked.js가 없으면 기본 처리
    return '<pre>' + text + '</pre>';
}

// HTML 이스케이프 (사용자 입력용)
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
