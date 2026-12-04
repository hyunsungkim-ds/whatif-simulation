// Consent text: edit consentSections below. Bump CONSENT_VERSION in app.js when the wording changes.
export const strings = {
  ko: {
    confirm: '확인',
    leave: '나가기', taskDone: '완료',
    consentTitle: '연구 참여 동의서',
    consentSections: [
      ['연구 목적', '인공지능이 만든 축구 장면이 실제 경기처럼 보이는지, 경기 분석에 쓸 만한지 평가하는 연구입니다. KAIST AI618 수업 프로젝트로 진행합니다.'],
      ['참여 내용', '약 15분 동안 실제 경기처럼 보이는 순서로 영상의 순위를 매기고 패스를 받을 선수를 고릅니다.'],
      ['수집하는 정보', '이름, 과제별 응답과 선택한 선수, 응답에 걸린 시간, 브라우저 종류와 화면 크기를 기록합니다.'],
      ['이용과 보관', '기록은 이 연구의 분석에만 쓰고, 결과는 개인을 알아볼 수 없는 형태로만 발표합니다. 이름은 분석 전에 지우고, 연구가 끝나면 기록을 폐기합니다.'],
      ['참여와 중단', '참여는 자유입니다. 언제든 나가기를 눌러 그만둘 수 있고, 다시 로그인하면 이어서 할 수 있습니다. 그만두어도 불이익은 없습니다.']
    ],
    consentAgree: '위 내용을 읽었으며 연구 참여에 동의합니다.', consentButton: '동의하고 시작',
    q1Title: '실제 장면 맞추기 1', q2Title: '실제 장면 맞추기 2',
    rankSteps: n => [
      `같은 2초에서 이어지는 영상 ${n}개 중 하나만 실제 경기입니다.`,
      '실제 경기 같을수록 높은 순위를 주고, AI가 만든 것 같을수록 낮게 둡니다.',
      '순위를 다 정하면 확신하는 정도를 고르고 제출합니다.'
    ],
    confidence: '확신', confidenceQuestion: '얼마나 확신하나요?', confidenceLow: '전혀', confidenceHigh: '매우',
    submit: '제출', prevVideo: '이전 영상', nextVideo: '다음 영상', prevScene: '‹ 이전 장면', nextScene: '다음 장면 ›', rankPlaceholder: '순위 선택', rankOf: '{letter} 순위',
    ordinals: ['1위', '2위', '3위', '4위', '5위', '6위', '7위', '8위'],
    q3Title: '패스할 선수 고르기',
    q3Steps: [
      '2초 장면이 멈추면 공을 가진 선수가 패스할 팀원을 누르세요.',
      '공을 가진 선수를 누르면 드리블합니다. 2초 넘게 공을 갖고 있거나 공을 몰고 5m 넘게 움직입니다.',
      '어려운 패스는 실패할 수 있고, 실제 경기에서 드문 선택은 결과가 어색할 수 있습니다. 같은 선수를 골라도 매번 결과가 다릅니다.'
    ],
    dribble: '드리블', replayVideo: '다시 보기', pickAgain: '다시 고르기', picks: '선택',
    stages: {queued: '차례를 기다리는 중', infer: '플레이를 만드는 중', render: '영상을 그리는 중'},
    follow: '고른 대로 움직였다', realism: '실제 경기에서 나올 법하다', useful: '경기 분석에 쓸 만하다',
    disagree: '전혀 아니다', agree: '매우 그렇다',
    play: '재생', pause: '일시 정지', replay: '다시 재생', progress: '재생 위치',
    loadError: '데이터를 불러오지 못했습니다.', retry: '다시 시도',
    generateError: '장면을 만들지 못했습니다. 다시 시도하세요.', candidate: '장면 {letter}',
    title: 'AI618. Team 3 Project : Generative Forecasting and Counterfactual Simulation of Soccer Plays',
    titleCourse: 'AI618. Team 3 Project', titleProject: 'Generative Forecasting and Counterfactual Simulation of Soccer Plays',
    scene: '장면 {n}', guide: '가이드', history: 'History', menu: '과제', breadcrumb: '현재 위치', timeSpent: '걸린 시간',
    colTask: '과제', colScene: '장면', colAnswer: '선택', colTime: '시간', review: '다시 보기',
    historyEmpty: '아직 제출한 답이 없습니다.',
    ratingsShort: '평가',
    login: '로그인', loginId: '아이디 (본인 이름)', loginPassword: '비밀번호 (휴대전화 뒤 네 자리)', loginButton: '로그인',
    errWrong: '비밀번호가 맞지 않습니다.', errLocked: '여러 번 틀려 잠시 막혔습니다. 5분 뒤 다시 시도하세요.',
    errInvalid: '비밀번호는 숫자 네 자리입니다.', errNetwork: '서버에 연결하지 못했습니다.',
    admin: '관리자', logout: '로그아웃', exportExcel: 'Excel 내보내기', exporting: '내보내는 중', refresh: '새로고침',
    statParticipants: '참가자 수', statAllDone: '모든 장면 제출', statAverage: '평균 총 시간',
    participantsHeading: '참가자', statsHeading: '장면별 통계', noParticipants: '아직 참가자가 없습니다.',
    colParticipant: '참가자', colConsent: '동의', colTotal: '총 시간', colComplete: '모두 제출', colLast: '마지막 기록',
    colResponses: '응답 수', colMetric: '지표', colValue: '값', yes: '예', no: '아니오',
    shortTask: {q1: 'Q1', q2: 'Q2', q3: 'Q3'}
  },
  en: {
    confirm: 'OK',
    leave: 'Log out', taskDone: 'Done',
    consentTitle: 'Consent to take part',
    consentSections: [
      ['Purpose', 'This study asks whether soccer scenes made by an AI model look like real matches and are useful for match analysis. It is a KAIST AI618 course project.'],
      ['What you do', 'In about 15 minutes, you rank videos by which looks most like the real match and pick a player to receive the ball.'],
      ['What we record', 'Your name, your answers and player selections, how long each answer took, and your browser type and screen size.'],
      ['Use and storage', 'The records are used only for this study, and results are reported only in a form that cannot identify you. Names are removed before analysis and the records are deleted when the study ends.'],
      ['Taking part', 'Taking part is voluntary. You can stop at any time with Log out and continue later by logging in again, with no penalty.']
    ],
    consentAgree: 'I have read the above and agree to take part.', consentButton: 'Agree and start',
    q1Title: 'Spot the real play 1', q2Title: 'Spot the real play 2',
    rankSteps: n => [
      `All ${n} videos start from the same 2 s. Only one is the real match.`,
      'Rank the most real-looking first and the most AI-looking last.',
      'Then pick how sure you are and submit.'
    ],
    confidence: 'Confidence', confidenceQuestion: 'How sure are you?', confidenceLow: 'Not at all', confidenceHigh: 'Very',
    submit: 'Submit', prevVideo: 'Previous video', nextVideo: 'Next video', prevScene: '‹ Previous', nextScene: 'Next ›', rankPlaceholder: 'Rank', rankOf: 'Rank for {letter}',
    ordinals: ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th'],
    q3Title: 'Pick who gets the ball',
    q3Steps: [
      'When the clip stops, tap the teammate the ball holder should pass to.',
      'Tap the ball holder to dribble: keep the ball over 2 s or carry it more than 5 m.',
      'Hard passes can fail, and rare choices can look odd. The same pick gives a different result each time.'
    ],
    dribble: 'dribble', replayVideo: 'Replay', pickAgain: 'Pick again', picks: 'Picks',
    stages: {queued: 'Waiting', infer: 'Generating the play', render: 'Drawing the video'},
    follow: 'It did what I picked', realism: 'It could happen in a real match', useful: 'It is useful for match analysis',
    disagree: 'Strongly disagree', agree: 'Strongly agree',
    play: 'Play', pause: 'Pause', replay: 'Replay', progress: 'Playback position',
    loadError: 'Could not load the data.', retry: 'Retry',
    generateError: 'Could not generate the scene. Try again.', candidate: 'Scene {letter}',
    title: 'AI618. Team 3 Project : Generative Forecasting and Counterfactual Simulation of Soccer Plays',
    titleCourse: 'AI618. Team 3 Project', titleProject: 'Generative Forecasting and Counterfactual Simulation of Soccer Plays',
    scene: 'Scene {n}', guide: 'Guide', history: 'History', menu: 'Tasks', breadcrumb: 'You are here', timeSpent: 'Time spent',
    colTask: 'Task', colScene: 'Scene', colAnswer: 'Answer', colTime: 'Time', review: 'Review',
    historyEmpty: 'No answers submitted yet.',
    ratingsShort: 'Ratings',
    login: 'Log in', loginId: 'ID (your name)', loginPassword: 'Password (last four digits of your phone)', loginButton: 'Log in',
    errWrong: 'The password does not match.', errLocked: 'Too many wrong tries. Try again in 5 minutes.',
    errInvalid: 'The password is four digits.', errNetwork: 'Could not reach the server.',
    admin: 'Admin', logout: 'Log out', exportExcel: 'Export to Excel', exporting: 'Exporting', refresh: 'Refresh',
    statParticipants: 'Participants', statAllDone: 'All scenes submitted', statAverage: 'Average total time',
    participantsHeading: 'Participants', statsHeading: 'Per-scene statistics', noParticipants: 'No participants yet.',
    colParticipant: 'Participant', colConsent: 'Consent', colTotal: 'Total time', colComplete: 'All submitted', colLast: 'Last record',
    colResponses: 'Responses', colMetric: 'Metric', colValue: 'Value', yes: 'Yes', no: 'No',
    shortTask: {q1: 'Q1', q2: 'Q2', q3: 'Q3'}
  }
};
