// メニューに足す部品（2027-01-02）。持ち主だけの段と、いちばん下の「通知の設定」
export const ownerMenu = href => `<div class="mown"><h3 class="mh">持ち主だけ</h3><div><a href="${href}"><span>管理ページ<small>申請・使っている人・記録（Face ID で入る）</small></span></a></div></div>`;
export const notiMenu = () => `<a class="mnoti" href="/_auth/notify"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 17V11a6 6 0 0 1 12 0v6l2 2H4z"/><path d="M10 21h4"/></svg><span>通知の設定<small>おすすめ・締切10分前をスマホに届ける</small></span></a>`;
