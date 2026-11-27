const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fixed = (value, precision = 4) => value == null ? '—' : typeof value === 'number' ? String(Number(value.toFixed(precision))) : String(value);
const percent = n => n == null ? '—' : (100 * n).toFixed(1) + '%';
const scanURL = (suffix = '') => '/api/scans/' + store.focus.scan.id + suffix;
const kindLabel = {
  scale:'纸张标尺', grid:'退格与墨色', probe:'原像点读', paper:'纸况标记', band:'纸道导览',
  trace:'纸道描迹', arrival:'到时读签', measures:'区间量读', signal:'振幅复算',
  ticks:'秒齿巡检', 'image-audit':'扫描质检', 'paper-findings':'纸况巡检',
  restoration:'褪色原图校读', compare:'复扫比绘', rectify:'纸带校正', cutout:'放大取读',
  board:'裁片复核板', dossiers:'读签见证卡', tonal:'扫描灰阶校验', outline:'纸边取景', spectrum:'波谱读片', landmarks:'刻痕套准',
  splice:'双扫换片拼接', 'splice-arrival':'拼接到时读签',
};
const optionsOrder = Object.entries(kindLabel);
const decisionText = {entered:'可登记',recheck:'待复查',check_quiet:'基线窗待复查',confirmed:'已确认',return:'待补',unreadable:'不可读'};
const maskText = {missing:'无原扫',fold:'折痕',note:'原注',tear:'破损',checked:'已核对'};
const store = {collections:[], scans:[], focus:null, result:null, tool:'scale', layer:'original', zoom:1, picker:null, detailRequest:0, activeRequest:0};

async function api(url, {method = 'GET', data, file, expect = 'json'} = {}) {
  const config = {method};
  if (file) config.body = file;
  if (data !== undefined) {
    config.headers = {'Content-Type':'application/json'};
    config.body = JSON.stringify(data);
  }
  const response = await fetch(url, config);
  if (!response.ok) {
    let error;
    try { error = await response.json(); } catch { error = {}; }
    throw new Error(error.error || '请求失败（' + response.status + '）');
  }
  if (response.status === 204) return;
  if (expect === 'blob') return response.blob();
  return response.json();
}
function toast(message, error = false) {
  const node = document.createElement('div');
  node.className = 'toast' + (error ? ' error' : '');
  node.textContent = message;
  $('#toasts').append(node);
  window.setTimeout(() => node.remove(), error ? 5900 : 3500);
}
async function busy(button, task) {
  if (button?.disabled) return;
  if (button) button.disabled = true;
  try { return await task(); }
  catch(error) { toast(error.message, true); }
  finally { if (button) button.disabled = false; }
}
function saveFile(blob, name) {
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function opt(rows, selected) {
  return rows.map(row => {
    const [value, label] = Array.isArray(row) ? row : [row, row];
    return '<option value="' + esc(value) + '"' + (String(value) === String(selected) ? ' selected' : '') + '>' + esc(label) + '</option>';
  }).join('');
}
function field(name, label, value = '', type = 'number', attrs = '') {
  return '<label class="field">' + esc(label) + '<input name="' + esc(name) + '" type="' + type + '" value="' + esc(value) + '" ' + (type === 'number' ? 'step="any" ' : '') + attrs + '></label>';
}
function select(name, label, rows, selected) {
  return '<label class="field">' + esc(label) + '<select name="' + name + '">' + opt(rows, selected) + '</select></label>';
}
function check(name, label, selected = false) {
  return '<label class="field contained"><input name="' + name + '" type="checkbox"' + (selected ? ' checked' : '') + '>' + esc(label) + '</label>';
}
function textarea(name, label, value, placeholder = '') {
  return '<label class="field">' + esc(label) + '<textarea name="' + name + '" placeholder="' + esc(placeholder) + '">' + esc(value) + '</textarea></label>';
}
function block(legend, fields, wide = false) {
  return '<fieldset class="fieldset"><legend>' + esc(legend) + '</legend><div class="fields' + (wide ? ' four' : '') + '">' + fields + '</div></fieldset>';
}
function submit(label) { return '<button class="primary" type="submit">' + esc(label) + '</button>'; }
function argumentsOf(form) {
  const values = {};
  for (const element of form.elements) {
    if (!element.name) continue;
    if (element.type === 'checkbox') values[element.name] = element.checked;
    else if (element.type === 'number') values[element.name] = element.value === '' ? null : Number(element.value);
    else values[element.name] = element.value;
  }
  return values;
}
function statusPanel(label, value, extra = {}) {
  return '<div class="readout"><strong>' + esc(label) + '</strong>' + (value ? '<p>' + esc(value) + '</p>' : '') + cards(extra) + '</div>';
}
function cards(values) {
  const pairs = Object.entries(values);
  if (!pairs.length) return '';
  return '<div class="key-values">' + pairs.map(([name,value]) => '<div><span>' + esc(name) + '</span><strong>' + esc(fixed(value)) + '</strong></div>').join('') + '</div>';
}
function rawDetails(data, title = '查看测读明细') {
  return '<details><summary>' + esc(title) + '</summary><pre>' + esc(JSON.stringify(data, null, 2)) + '</pre></details>';
}
function pickPoint(kind, target, label) {
  return '<button type="button" class="plain" data-pick="' + kind + '" data-target="' + target + '">' + esc(label) + '</button>';
}
function boxFields(box, prefix = 'box') {
  return block('原图矩形框 · px', [['left','左'],['top','上'],['right','右'],['bottom','下']].map(([key,label]) =>
    field(prefix + '_' + key, label, box[key], 'number', 'min="0" required')
  ).join(''), true);
}
const readBox = (v, prefix = 'box') => Object.fromEntries(['left','top','right','bottom'].map(key => [key, v[prefix + '_' + key]]));
const pointFields = (prefix,label,x,y) => block(label, field(prefix+'_x','X',x,'number','required')+field(prefix+'_y','Y',y,'number','required'));
const position = (value, prefix) => ({x:value[prefix+'_x'],y:value[prefix+'_y']});
const intervalFields = (name,label,a,b) => block(label,field(name+'_start','由',a,'number','required')+field(name+'_stop','到',b,'number','required'));
const interval = (value, prefix) => ({start:value[prefix+'_start'],stop:value[prefix+'_stop']});
function parseRows(s, fields, numeric = true) {
  return s.trim().split(/\n/).filter(Boolean).map(line => {
    const cols = line.trim().split(/[\s,，]+/);
    if (cols.length !== fields.length) throw Error('每行应有 ' + fields.length + ' 个值。');
    return Object.fromEntries(fields.map((key,i) => [key,numeric ? Number(cols[i]) : cols[i]]));
  });
}
function traceSelect(name = 'trace') {
  const traces = store.focus.results.filter(r => r.kind === 'trace' && r.validity.current);
  return select(name,'已保存描迹',traces.length ? traces.map(row => [row.id, row.name + ' · ' + row.added.slice(11,19)]) : [['','先保存一份描迹']]);
}
function normalBounds(category) {
  const s = store.focus.scan, {width:w, height:h} = s;
  if (s.origin === 'synthetic' && w === 1024 && h === 360) {
    const options = {trace:[32,129,990,208],ticks:[33,63,980,88],band:[32,111,986,290],cutout:[322,138,476,205],image:[26,45,999,320]};
    return Object.fromEntries(['left','top','right','bottom'].map((k,i) => [k,(options[category] || options.image)[i]]));
  }
  const mx = Math.floor(w * .03), my = Math.floor(h * .05);
  const height = Math.min(180,Math.max(8,Math.floor(h * .23)));
  if (category === 'trace') return {left:mx, top:Math.max(0, Math.floor((h-height)/2)), right:Math.min(w-mx,mx+1800),bottom:Math.min(h,Math.floor((h+height)/2))};
  const targetWidth = Math.min(w - mx, mx + 1200), targetHeight = Math.min(h - my,my + 900);
  if (category === 'cutout') return {left:mx, top:my, right:Math.min(w,mx+200),bottom:Math.min(h,my+100)};
  return {left:mx,top:my,right:targetWidth,bottom:targetHeight};
}
function operatorForm(message, body) {
  return '<p class="hint">' + esc(message) + '</p><form id="tool-form">' + body + '</form><div id="tool-output"></div>';
}
function toolForm(key) {
  const scan = store.focus.scan;
  const scale = store.focus.settings.scale?.data || store.focus.suggested_scale;
  const paperBox = normalBounds('image'), duration = Math.min(60, scale.seconds_extent);
  const phaseWindow = scan.origin === 'synthetic' ? [3,20,21.5,38] : [0,duration*.2,duration*.25,duration*.7];
  if (key === 'scale') {
    return operatorForm('在原图上指定起点、走时点和振幅点。秒标可补入走时不均的段落。',
      '<div class="tool-actions">' + pickPoint('point','zero','取起点') + pickPoint('point','timing','取走时点') + pickPoint('point','amplitude','取振幅点') +
      (scan.origin === 'synthetic' ? '<button type="button" class="plain" id="demo-scale">用练习标尺</button>' : '') +
      '</div>' + pointFields('zero','起点 · px',scale.zero.x,scale.zero.y) + pointFields('timing','走时点 · px',scale.timing.x,scale.timing.y) +
      pointFields('amplitude','振幅点 · px',scale.amplitude.x,scale.amplitude.y) +
      '<div class="fields">' + field('seconds_extent','走时跨度 / s',scale.seconds_extent,'number','required') +
      field('mm_extent','振幅间距 / mm',scale.mm_extent,'number','required') + '</div>' + field('start','起点时刻 · ISO',scale.start || '', 'text', 'placeholder="1964-10-21T00:00:00Z"') +
      textarea('marks','补充秒标（每行 X Y 累计秒）',scale.marks.map(p => [p.x,p.y,p.seconds].join(' ')).join('\n')) + submit('保存标尺'));
  }
  if (key === 'grid') {
    const grid = store.focus.settings.grid?.data || store.focus.suggested_grid;
    return operatorForm('选择纸格的颜料色。格色图层可看到退格首先改动的位置。',
      select('pigment','格色',[['red','红褐格'],['blue','蓝格'],['green','绿格'],['sample','用取样颜色'],['none','原墨']],grid.pigment) +
      '<div class="tool-actions">' + pickPoint('pigment','grid','图上取格色') + '</div>' + field('sample','取样 RGB',grid.sample.join(', '),'text') +
      field('tolerance','容差',grid.tolerance) + field('strength','退格强度',grid.strength) + field('preserve','深墨保护',grid.preserve) +
      check('balance','校平纸底',grid.balance) + submit('保存并看退格'));
  }
  if (key === 'probe') {
    return operatorForm('图上点读会回报原件颜色与标尺位置。可直接输入原像素。',
      '<div class="tool-actions">' + pickPoint('probe','probe','在原图点读') + '</div>' +
      pointFields('probe','原扫位置',Math.round(scan.width/2),Math.round(scan.height/2)) + field('radius','点读邻域 / px',3) + submit('读取像点'));
  }
  if (key === 'paper') {
    return operatorForm('为折痕或破损框定原扫区域。后续描迹与质检会保留这些证据边界。',
      '<div class="tool-actions">' + pickPoint('box','box','图上框选') + '</div>' + boxFields(normalBounds('cutout')) +
      select('kind','纸况分类',Object.entries(maskText),'fold') + field('title','标记名','纸面折痕','text','required') +
      textarea('notes','观察说明','') + submit('保存纸况标记'));
  }
  if (key === 'trace') {
    return operatorForm('框出一条笔道。遇到邻近的墨线，可在原图加几个落笔点。',
      '<div class="tool-actions">' + pickPoint('box','box','图上框选') + pickPoint('anchor','anchors','加入落笔点') + '</div>' +
      boxFields(normalBounds('trace')) + field('name','纸道名','主记录笔','text','required') +
      textarea('anchors','落笔点（每行 X Y）','') + '<div class="fields">' + field('maximum_step','相邻最大跳笔 / px',8) +
      field('weight','跳笔惩罚',.04) + '</div>' + field('confidence_floor','墨迹下限',.27) + submit('描线并保存'));
  }
  if (key === 'arrival') {
    return operatorForm('取前段原墨估计平静基线，核对寻读窗内的偏转门槛和持续时间。',
      traceSelect() + field('label','读签名','P 波读签','text') +
      select('phase','波段',[['P','P 波'],['S','S 波'],['coda','尾波'],['uncategorized','未分段']],'P') +
      intervalFields('quiet','平静窗 / s',phaseWindow[0],phaseWindow[1]) + intervalFields('search','寻读窗 / s',phaseWindow[2],phaseWindow[3]) +
      '<div class="fields">' + field('threshold','偏转门槛 / mm',.42) + field('hold','持续 / s',.45) + '</div>' +
      select('polarity','偏转方向',[['either','任一方向'],['up','向上'],['down','向下']],'either') + submit('生成到时读签'));
  }
  if (key === 'measures' || key === 'signal') {
    const extras = key === 'measures' ? field('quantile','绝对振幅百分位',.95) :
      select('center','去趋势',[['median','中位线'],['robust-line','稳健直线'],['zero','保留原零线']],'median') +
      field('threshold','峰肩高 / mm',.20) + field('shortest','最短周期 / s',.35) + check('marks','标示峰位',true);
    return operatorForm('在已描出的笔道上指定带尺时间窗口，量读有原墨支持的样点。',
      traceSelect() + intervalFields('window','走时 / s',phaseWindow[2],phaseWindow[3]) + extras + submit('保存'+kindLabel[key]));
  }
  if (key === 'ticks') {
    return operatorForm('沿纸上印过的时齿切一条窄带，检查齿位以及与标定的间隔差。',
      '<div class="tool-actions">' + pickPoint('box','box','框选时齿带') + '</div>' + boxFields(normalBounds('ticks')) +
      select('polarity','秒齿',[['dark','深色时齿'],['light','亮缝']],'dark') + field('period','标准秒距',1) +
      field('sensitivity','明显度',.075) + field('minimum_distance','最小间距 / px',8) + submit('巡检秒齿并保存'));
  }
  if (key === 'spectrum') {
    return operatorForm('用已有描迹检查频带。谱窗只在连续有证据的纸段上取样。',
      traceSelect() + intervalFields('window','走时 / s',phaseWindow[2],phaseWindow[3]) +
      intervalFields('frequency','频段 / Hz',.1,7.5) + field('frame_seconds','谱窗 / s',2) + field('overlap','重合比例',.5) +
      select('taper','加窗',[['hann','Hann'],['blackman','Blackman'],['box','矩形窗']],'hann') + submit('保存波谱读片'));
  }
  if (key === 'landmarks') {
    const rows = store.scans.filter(s => s.id !== scan.id && s.collection_id === scan.collection_id);
    return operatorForm('用两张复扫可辨认的同名刻痕，将复扫图套到当前原图。裁片中的失去原扫区域会呈现不同颜色。',
      select('other','复扫纸图',rows.length ? rows.map(s=>[s.id,s.title]) : [['','请先导入复扫纸图']]) + boxFields(paperBox) +
      textarea('points','每行  主图 X Y  复扫 X Y','', '32 52 36 52') +
      select('model','套准变形',[['similarity','旋转与统一缩放'],['affine','仿射']],'similarity') +
      field('tolerance','同名点容差 / px',2) + field('mix','复扫图叠画份量',.45) + submit('保存刻痕套准'));
  }
  if (key === 'compare' || key === 'rectify') {
    const rows = store.scans.filter(s => s.id !== scan.id && s.collection_id === scan.collection_id);
    const extra = key === 'compare' ? select('other','另一张已标尺原扫',rows.length ? rows.map(s => [s.id,s.title]) : [['','请先导入另一张']]) +
      select('mode','显影方式',[['overlay','双色并看'],['difference','亮度差图'],['wipe','左右并排']],'overlay') +
      '<div class="fields">' + field('offset','B 加时 / s',0) + field('threshold','差异门槛',.22) + '</div>' : field('pixels_per_second','每秒显示像素',16) + field('pixels_per_mm','每毫米显示像素',20);
    return operatorForm('按已存纸尺生成共同时间和毫米坐标。标尺及扫描边界在图上可回查。',
      extra + intervalFields('time','纸带秒窗',0,Math.min(50,duration)) + intervalFields('amplitude','振幅 / mm',-4,4) + submit('保存'+kindLabel[key]));
  }
  if (key === 'splice' || key === 'splice-arrival') {
    const peers = store.scans.filter(s => s.id !== scan.id && s.collection_id === scan.collection_id);
    if (key === 'splice') {
      const myTraces = store.focus.results.filter(r => r.kind === 'trace' && r.validity.current);
      const defaultWindow = scan.origin === 'synthetic' ? [32, 45] : [0, Math.min(30, duration)];
      return operatorForm('两张同一鼓段的原扫各自留开头与结尾。按同一台站时刻在换片秒窗内落接，折痕与少纸缺口原样保留，不补造墨迹。',
        select('first_trace','前一张描迹（留开头）',myTraces.length ? myTraces.map(r=>[r.id,r.name]) : [['','当前扫描先保存描迹']]) +
        select('second','后一张原扫（留结尾）',peers.length ? peers.map(s=>[s.id,s.title]) : [['','请先导入后一张原扫']]) +
        select('second_trace','后一张描迹',[['','选定后一张原扫后，在其页面保存描迹']]) +
        intervalFields('window','换片秒窗 / 台站 s',defaultWindow[0],defaultWindow[1]) +
        '<div class="fields">' + field('tolerance_mm','接点允许错位 / mm',1.0) + field('keep_seconds','两侧至少连续原墨 / s',1.0) + '</div>' +
        select('preference','接点取舍',[['clarity','尽量多留清楚墨线'],['steady','尽量小改变接处笔向']],'clarity') +
        '<div class="fields">' + field('width','拼接线宽 / px',1100) + field('height','拼接线高 / px',260) + '</div>' +
        submit('计算接点并拼接'));
    }
    const splices = store.focus.results.filter(r => r.kind === 'splice' && r.validity.current);
    return operatorForm('在拼接描迹上做到时读签。门槛跨越点与持续末点分在接点两侧时，会要求一份原扫单独证实后才登记，否则留待复查。',
      select('splice','已保存换片拼接',splices.length ? splices.map(r=>[r.id,r.name+' · '+r.added.slice(11,19)]) : [['','先保存换片拼接']]) +
      field('label','读签名','拼接 P 波读签','text') +
      select('phase','波段',[['P','P 波'],['S','S 波'],['coda','尾波'],['uncategorized','未分段']],'P') +
      intervalFields('quiet','平静窗 / s',phaseWindow[0],phaseWindow[1]) + intervalFields('search','寻读窗 / 台站 s',phaseWindow[2],phaseWindow[3]) +
      '<div class="fields">' + field('threshold','偏转门槛 / mm',.42) + field('hold','持续 / s',.45) + '</div>' +
      select('polarity','偏转方向',[['either','任一方向'],['up','向上'],['down','向下']],'either') + submit('生成拼接到时读签'));
  }
  if (key === 'board') {
    const small = normalBounds('cutout');
    const regionText = [small.left,small.top,small.right,small.bottom].join(' ');
    return operatorForm('填写一到八片原图裁幅。实尺印刷采用扫描双轴 DPI，图板留校核尺。',
      field('name','图板名','Archive proof','text','required') +
      textarea('regions','每行左 上 右 下 / px',regionText) +
      select('paper','纸张',['A4','Letter'],'A4') + select('orientation','方向',[['landscape','横版'],['portrait','竖版']],'landscape')+
      select('fitting','图版比例',[['indexed','索引缩图'],['actual','原件实尺']],'indexed')+
      '<div class="fields">' + field('density','DPI',144) + field('margin_mm','装订边 / mm',12) + '</div>' +
      field('proof_mm','校核尺 / mm',30) + submit('制作复核板'));
  }
  if (key === 'dossiers') {
    const signed = store.focus.results.filter(row => row.kind === 'arrival' && row.validity.current);
    return operatorForm('从一张已登记读签生成可打印的原墨放大和时标签。',
      select('arrival','已保存读签',signed.length ? signed.map(r => [r.id,r.name]) : [['','请先生成读签']]) +
      field('name','证据卡名','Arrival witness','text') + field('before','时标前秒',1.4) + field('after','时标后秒',2.2) +
      field('padding','取景边留 / px',14) + check('show_measure','显示标尺偏转框',true) + submit('制作见证卡'));
  }
  const presets = {
    band:['先找纸上近似横向的读带位置。',normalBounds('band'),field('spacing','最小道间距 / px',24)+field('floor','最小强度',.06)+field('spread','框半高 / px',13)],
    'image-audit':['按小格核对纸面覆盖、裁白和明暗差。',paperBox,field('grid_size','质检分格',4)+field('low_clip','纯黑阈值',.025)+field('high_clip','纯白阈值',.975)+field('min_dark','最低格内明暗差',.15)],
    'paper-findings':['找出可能的褪印、划痕与污迹，再回原图核对。',paperBox,field('contrast','局部明暗异常',.16)+field('minimal_area','最少相连原像素',20)+field('noise_sigma','背景纹理 / px',6)],
    restoration:['在放大框里校读退色墨迹，保留原像与校读副图。',paperBox,select('curve','曲线',[['soft','柔性曲线'],['levels','全局拉伸'],['local','局部提线']],'soft')+field('intensity','校读强度',.75)+field('gamma','中间调',.88)+check('balance','保留原纸颜色',true)],
    cutout:['放大一个原件细部，并照纸尺或像素坐标加边标。',normalBounds('cutout'),field('enlargement','放大倍数',2)+select('rulers','边标种类',[['pixel','像素'],['physical','秒及毫米'],['none','无']],'pixel')+select('loss','无原扫区域',[['outline','斜线显示'],['clear','透明'],['paper','暖色底']],'outline')],
    outline:['在覆盖范围内估计实物纸边，核对偏移和旋向。',paperBox,field('margin','最小纸边外留 / px',4)+field('contrast','最低边差',.13)],
    tonal:['框选五格灰阶标板中的整条横带。通过分格亮度检查扫描曝光。',normalBounds('cutout'),field('patches','灰块数',5)+field('minimum_gap','最小灰阶差',.045)+select('order','灰阶走向',[['ascending','从黑到白'],['descending','从白到黑']],'ascending')],
  };
  const [hint,box,extra] = presets[key];
  return operatorForm(hint,'<div class="tool-actions">' + pickPoint('box','box','在图上框选') + '</div>' + boxFields(box) + extra + submit('保存'+kindLabel[key]));
}

function showTool() {
  const node = $('#tool-panel');
  if (!store.focus) { node.innerHTML='<p class="empty">先从馆藏中选一张扫描。</p>'; return; }
  const key = store.tool;
  node.innerHTML='<h3>'+esc(kindLabel[key])+'</h3>'+toolForm(key);
  const form = $('#tool-form');
  form.addEventListener('submit', event => { event.preventDefault(); busy(event.submitter, () => runTool(key,form)); });
  $$('[data-pick]',node).forEach(button => button.onclick=() => startPicking(button.dataset.pick,button.dataset.target));
  const tutorial = $('#demo-scale');
  if (tutorial) tutorial.onclick=() => {
    const x = store.focus.scan.title.includes('标准') ? 32 : 36;
    changeFields(form,{zero_x:x,zero_y:173,timing_x:x+960,timing_y:173,amplitude_x:x,amplitude_y:141,seconds_extent:60,mm_extent:2,start:'1964-10-21T00:00:00Z'});
    toast('已填入这份合成练习件的纸尺');
  };
  if (key === 'paper') showNotes();
  if (key === 'splice') wireSpliceForm(form);
}
function wireSpliceForm(form) {
  const secondSelect = form.elements.second, traceSelect = form.elements.second_trace;
  async function refresh() {
    const id = secondSelect.value;
    if (!id) { traceSelect.innerHTML = opt([['','选定后一张原扫后，在其页面保存描迹']]); return; }
    const state = await api('/api/scans/' + id);
    const traces = state.results.filter(r => r.kind === 'trace' && r.validity.current);
    traceSelect.innerHTML = opt(traces.length ? traces.map(r => [r.id, r.name + ' · ' + r.added.slice(11,19)])
      : [['','该原扫还没有当前有效的描迹']]);
  }
  secondSelect.onchange = () => busy(null, refresh);
  refresh();
}
function showNotes() {
  const out = $('#tool-output');
  out.innerHTML=store.focus.annotations.length ? store.focus.annotations.map(row =>
    '<div class="tag-row"><div><strong>'+esc(row.title)+'</strong><br><small>'+esc(maskText[row.kind])+'</small></div><div><a class="button plain" href="'+scanURL('/annotations/'+row.id+'/crop?download=1')+'">裁片</a> <button type="button" class="plain" data-remove="'+row.id+'">删除</button></div></div>').join('') : '<p class="empty">还没有纸况标记。</p>';
  $$('[data-remove]',out).forEach(button => button.onclick=()=>busy(button,async () => {
    await api(scanURL('/annotations/'+button.dataset.remove),{method:'DELETE'});
    await refreshFocus();
    setLayer('marked');
  }));
}
async function runTool(key,form) {
  const value=argumentsOf(form);
  if (key === 'scale' || key === 'grid') {
    const data = key === 'scale' ? {...value, zero:position(value,'zero'),timing:position(value,'timing'),amplitude:position(value,'amplitude'),marks:parseRows(value.marks,['x','y','seconds'])} :
      {...value,sample:value.sample.split(/[,， ]+/).filter(Boolean).map(Number)};
    const saved = await api(scanURL('/settings/'+key),{method:'PUT',data:{data,revision:store.focus.settings[key]?.revision || 0}});
    await refreshFocus();
    if (key === 'grid') setLayer('ink');
    else $('#tool-output').innerHTML=statusPanel('纸尺已保存','',{'振幅毫米 / px':saved.summary.amplitude_mm_per_px,'走时分段':saved.summary.time_segments.length});
    toast('设置已保存');
    return;
  }
  if (key === 'probe') {
    await showProbe(position(value,'probe'),value.radius);
    return;
  }
  if (key === 'paper') {
    await api(scanURL('/annotations'),{method:'POST',data:{...value,region:readBox(value)}});
    await refreshFocus();
    setLayer('marked');
    toast('纸况记号已保存');
    return;
  }
  const box = readBox(value);
  let data = {...value,region:box,area:box,window:box};
  if (key==='trace') data.anchors=parseRows(value.anchors,['x','y']);
  if (key==='arrival') Object.assign(data,{quiet:interval(value,'quiet'),search:interval(value,'search')});
  if (key==='splice-arrival') Object.assign(data,{quiet:interval(value,'quiet'),search:interval(value,'search')});
  if (key==='splice') data.window=interval(value,'window');
  if (key==='measures' || key==='signal' || key==='spectrum') data.window=interval(value,'window');
  if (key==='spectrum') data.frequency=interval(value,'frequency');
  if (key==='landmarks') data.points=parseRows(value.points,['ax','ay','bx','by']).map(p=>({a:{x:p.ax,y:p.ay},b:{x:p.bx,y:p.by}}));
  if (key==='compare' || key==='rectify') Object.assign(data,{time:interval(value,'time'),amplitude:interval(value,'amplitude')});
  if (key==='board') data.regions=parseRows(value.regions,['left','top','right','bottom']);
  const record=await api(scanURL('/tools/'+key),{method:'POST',data});
  await refreshFocus({keepTool: true});
  await loadResult(record.id);
  $('#tool-output').innerHTML=statusPanel('工作成果已保存','在工作成果中可打开复核。');
  toast(kindLabel[key]+'已保存');
}
function changeFields(form, values) { Object.entries(values).forEach(([key,value]) => { if (form.elements[key]) form.elements[key].value=value; }); }
function startPicking(kind, target) {
  if (store.layer !== 'original' && kind !== 'box') setLayer('original');
  store.picker = {kind,target,start:null};
  $('#image-plane').classList.add('picking');
  $('#coordinate').textContent=kind==='box'?'从一角拖到另一角':'在原图上选择像点';
}
function cancelPicking() {
  store.picker=null;
  $('#image-plane').classList.remove('picking');
  $('#selection-overlay').innerHTML='';
}
function fromPointer(event){
  const bounds=$('#source-image').getBoundingClientRect(), s=store.focus.scan;
  return {x:Math.max(0,Math.min(s.width-1,Math.floor((event.clientX-bounds.left)/bounds.width*s.width))),
          y:Math.max(0,Math.min(s.height-1,Math.floor((event.clientY-bounds.top)/bounds.height*s.height)))};
}
const rangeBox=(a,b)=>({left:Math.min(a.x,b.x),top:Math.min(a.y,b.y),right:Math.max(a.x,b.x)+1,bottom:Math.max(a.y,b.y)+1});
async function showProbe(point,radius=3) {
  const read = await api(scanURL('/pixel-probe'),{method:'POST',data:{...point,radius}});
  $('#tool-output').innerHTML=statusPanel(read.support==='observed'?'有原扫':'没有可用原扫',
    '原图 '+point.x+'，'+point.y,{'累计秒':read.clock?.seconds,'振幅 / mm':read.clock?.mm,'原始 RGB':read.pixel_rgb?.join(', '),'原扫支持':read.observed+' / '+read.pixels})+
    rawDetails(read);
}
function prepareViewer() {
  const view=$('#image-plane');
  view.addEventListener('pointermove',event => {
    if(!store.focus)return;
    const p=fromPointer(event);
    $('#coordinate').textContent='原图 X '+p.x+'   Y '+p.y;
    if(store.picker?.kind==='box' && store.picker.start){
      const b=rangeBox(store.picker.start,p);
      $('#selection-overlay').innerHTML='<rect x="'+b.left+'" y="'+b.top+'" width="'+(b.right-b.left)+'" height="'+(b.bottom-b.top)+'"/>';
    }
  });
  view.addEventListener('pointerdown',event=>{
    if (store.picker?.kind!=='box') return;
    store.picker.start=fromPointer(event);
    view.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  view.addEventListener('pointerup',event=>{
    const current=store.picker;
    if(!current || !store.focus) return;
    const p=fromPointer(event), form=$('#tool-form');
    cancelPicking();
    if(current.kind==='box'&&current.start) {
      const box=rangeBox(current.start,p);
      changeFields(form,Object.fromEntries(Object.entries(box).map(([key,value])=>[current.target+'_'+key,value])));
    } else if(current.kind==='anchor') {
      const area=form.elements[current.target];
      area.value+=(area.value.trim()?'\n':'')+p.x+' '+p.y;
    } else if(current.kind==='pigment') {
      busy(null,async () => {
        const sample=await api(scanURL('/grid-color'),{method:'POST',data:p});
        form.elements.sample.value=sample.sample.join(', ');
        form.elements.pigment.value='sample';
        $('#tool-output').innerHTML=statusPanel(sample.gray_warning?'样点接近灰色':'已取格色',sample.sample.join(', '));
      });
    } else if(current.kind!=='box') {
      changeFields(form,{[current.target+'_x']:p.x,[current.target+'_y']:p.y});
      if(current.kind==='probe') busy(null,()=>showProbe(p,argumentsOf(form).radius));
    }
  });
  view.addEventListener('pointercancel',cancelPicking);
  window.addEventListener('keydown',event=>{if(event.key==='Escape')cancelPicking();});
}
function setLayer(layer) {
  store.layer=layer;
  $$('[data-layer]').forEach(button=>button.classList.toggle('active',button.dataset.layer===layer));
  if(!store.focus) return;
  const setting=store.focus.settings.grid?.revision || 0;
  const marker=store.focus.annotations.map(row=>row.id).join('.');
  $('#source-image').src=scanURL('/raster?view='+layer+'&rev='+setting+'&markers='+encodeURIComponent(marker));
}
function setZoom(zoom) {
  store.zoom=Math.max(1,Math.min(4,zoom));
  $('#image-plane').style.width=(100*store.zoom)+'%';
  $('#image-space').scrollLeft=0;
}
function drawScan() {
  const row=store.focus.scan;
  $('#placeholder').hidden=true;
  $('#image-plane').hidden=false;
  $('#selection-overlay').setAttribute('viewBox','0 0 '+row.width+' '+row.height);
  $('#scan-accession').textContent=row.accession+(row.station?'  /  '+row.station:'');
  $('#scan-heading').textContent=row.title;
  $('#scan-description').textContent=row.note || '原件页 '+row.page+' / '+row.pages+' · '+row.original_name;
  $('#source-actions').hidden=false;
  $('#source-download').href=scanURL('/original');
  $('#viewer-details').textContent=row.width+' × '+row.height+' px  ·  '+row.format+'  ·  '+percent(store.focus.paper.usable_fraction)+' 原扫';
  setLayer(store.layer);
}
async function reloadCollection() {
  const selected=$('#collection').value;
  store.collections=await api('/api/collections');
  $('#collection').innerHTML=opt([['','全部馆藏'],...store.collections.map(c=>[c.id,c.accession+' · '+c.name])],selected);
}
async function refreshListing() {
  const filters=new URLSearchParams({q:$('#scan-filter').value,collection:$('#collection').value});
  store.scans=await api('/api/scans?'+filters);
  drawListing();
  drawLibrary();
}
function drawListing(){
  const focus=store.focus?.scan.id;
  $('#scan-count').textContent=store.scans.length;
  $('#scan-list').innerHTML=store.scans.length ? store.scans.map(row=>
    '<button class="scan-card" aria-label="选择 '+esc(row.title)+'" aria-pressed="'+(focus===row.id)+'" data-scan="'+row.id+'"><img loading="lazy" src="/api/scans/'+row.id+'/thumbnail" alt=""><span>'+esc(row.title)+'</span><small>'+esc(row.event_date || '待标日期')+'  ·  '+row.width+'×'+row.height+'</small></button>'
  ).join('') : '<p class="empty">对应条件没有馆藏扫描。</p>';
  $$('[data-scan]').forEach(button=>button.onclick=()=>busy(button,()=>chooseScan(button.dataset.scan)));
}
async function chooseScan(id) {
  const pass=++store.activeRequest;
  const next=await api('/api/scans/'+id);
  if(pass!==store.activeRequest) return;
  store.focus=next;
  store.result=null;
  store.layer='original';
  cancelPicking();
  setZoom(1);
  drawScan();
  drawListing();
  drawResults();
  drawLibrary();
  showTool();
}
async function refreshFocus({keepTool=false}={}) {
  if(!store.focus)return;
  store.focus=await api(scanURL());
  drawScan();drawResults();drawLibrary();
  if(!keepTool)showTool();
}
function sourceJump(item) {
  if(item.scan_id!==store.focus.scan.id) return;
  const spot=item?.payload.reading?.source_pixel;
  if(!spot)return;
  setLayer('original');
  const cross=$('#selection-overlay');
  cross.innerHTML='<circle cx="'+spot.x+'" cy="'+spot.y+'" r="9"/>';
  $('#coordinate').textContent='读签来源 X '+fixed(spot.x)+'  Y '+fixed(spot.y);
  $('#image-space').scrollIntoView({block:'nearest',behavior:'smooth'});
}
function drawResults(){
  if(!store.focus)return;
  const rows=store.focus.results;
  $('#results-counter').textContent=rows.length+' 项';
  $('#result-tabs').innerHTML=rows.map(row=>'<button aria-label="打开 '+esc(row.name)+'" aria-pressed="'+(store.result?.id===row.id)+'" data-result="'+row.id+'">'+esc(row.name)+'</button>').join('');
  $$('[data-result]').forEach(button=>button.onclick=()=>busy(button,()=>loadResult(button.dataset.result)));
  paintResult();
}
async function loadResult(id){
  const run=++store.detailRequest;
  const details=await api('/api/results/'+id);
  if(run!==store.detailRequest||details.scan_id!==store.focus?.scan.id)return;
  store.result=details;
  drawResults();
}
function paintResult(){
  const out=$('#result-output'), item=store.result, p=item?.payload;
  if(!item){out.innerHTML='<p class="empty">在右侧工具中保存结果后，可在这里复核与下载。</p>';return;}
  const url='/api/results/'+item.id+'/asset/';
  const canCSV=['trace','ticks','compare','image-audit','signal','tonal','splice'].includes(item.kind);
  const links = (canCSV ? '<a class="button plain" href="'+url+'csv">表格 CSV</a>' : '') +
    (p.preview_digest ? '<a class="button plain" href="'+url+'preview?download=1">预览 PNG</a>' : '') +
    (p.density_digest ? '<a class="button plain" href="'+url+'density?download=1">诊断 PNG</a>' : '') +
    (p.pdf_digest ? '<a class="button plain" href="'+url+'pdf">打印 PDF</a>' : '');
  let content='';
  if(item.kind==='arrival'){
    const r=p.reading;
    content=statusPanel(decisionText[p.status]||p.status,p.reason,{'累计秒':r?.seconds,'台站时刻':r?.clock,'波段':r?.phase,'偏转 / mm':r?.offset_mm,'确认到 / s':r?.confirmed_to})+
      (r?'<button type="button" id="source-jump" class="plain">回到原扫读签点</button>':'');
  } else if(item.kind==='splice'){
    const j=p.junction;
    content=cards({'台站时差 / s':p.clock_offset_seconds,'合格接点':p.candidate_count,'接点台站秒':j.station_seconds,
      '接点错位 / mm':j.offset_mm,'接处笔向变化 / °':j.direction_change_deg,'连续墨迹':j.contiguous_ink?'是':'否',
      '保留缺口':p.merged.gaps.length,'左侧连续 / s':j.left_run_seconds,'右侧连续 / s':j.right_run_seconds})+
      spliceCandidates(item)+
      '<button type="button" id="splice-jump" class="plain">回看接点在两张原扫上的位置</button>';
  } else if(item.kind==='splice-arrival'){
    const r=p.reading, v=r?.verification;
    content=statusPanel(decisionText[p.status]||p.status,p.reason,
      {'累计秒':r?.seconds,'台站时刻':r?.clock,'波段':r?.phase,'偏转 / mm':r?.offset_mm,'确认到 / s':r?.confirmed_to,
       '跨越接点':r? (r.crosses_junction?'是':'否') : undefined,
       '单原扫核对':v ? (v.status==='entered_single_scan' ? '已证实 · '+v.scan_title : v.status==='within_single_scan' ? '无需跨接' : '无单扫证实') : undefined})+
      (r?'<button type="button" id="splice-arrival-jump" class="plain">回到原扫读签点</button>':'')+
      (r&&r.crosses_junction&&v?.onset_clock ? '<p class="readout">证实原扫 '+esc(v.scan_title)+' 内 '+esc(v.onset_clock)+'（本纸尺 '+fixed(v.onset_home_seconds)+' s）起，持续到 '+fixed(v.confirmed_home_seconds)+' s。</p>' : '');
  } else if(item.kind==='trace'){
    content=cards({'可读原迹':percent(p.summary.readable_fraction),'断笔段':p.summary.gaps,'首点 / s':p.summary.first,'末点 / s':p.summary.last,'峰峰值 / mm':p.summary.peak_to_peak_mm})+
      '<canvas class="spark" width="1000" height="150" id="trace-wave"></canvas>';
  } else if(item.kind==='image-audit'){
    content=cards({'待核对格':p.watch_cells,'原扫覆盖':percent(p.global.observed_fraction),'全白':percent(p.global.white_clip),'全黑':percent(p.global.black_clip)});
  } else if(item.kind==='board'){
    content=cards({'图板尺寸 / mm':p.expected_mm.join(' × '),'原扫裁片数':p.tiles.length,'标尺 / mm':p.measurement_bar.millimeters});
  } else if(item.kind==='measures'){
    content=cards({'可读原迹':percent(p.observed_fraction),'连续段数':p.continuous_runs,'覆盖 / s':p.observed_seconds,'峰峰值 / mm':p.peak_to_peak_mm,'中位振幅':p.center_mm});
  } else if(item.kind==='compare'){
    content=cards({'同覆盖像素':p.summary.joint_pixels,'只有 A':p.summary.a_only_pixels,'只有 B':p.summary.b_only_pixels,'强差异':percent(p.summary.difference_fraction)});
  } else{
    const labels={ticks:'时齿',possible_gaps:'待核断齿',median_spacing:'中位齿距 / s',bands:'纸带',shown:'待核纸况',observed_fraction:'原扫覆盖',included:'可复核',peaks:'峰数',energy_mm2s:'平方振幅积分',image_width:'宽度 / px',image_height:'高度 / px',adjusted_pixels:'校读像素',confirmed:'可登记'};
    content=cards(Object.fromEntries(Object.entries(p.summary || {}).filter(([,v])=>v==null || ['number','string','boolean'].includes(typeof v)).slice(0,6).map(([k,v])=>[labels[k]||k,v])));
  }
  const latest=item.reviews?.[0];
  const badge=item.validity.current ? '<span class="stamp">原扫依据当前有效</span>' : '<span class="stamp warning">源设置有变</span>';
  const summary={...p};
  if(Array.isArray(summary.samples)) summary.samples=summary.samples.slice(0,24);
  out.innerHTML='<div class="result-header"><h4>'+esc(item.name)+'</h4>'+badge+'</div>'+content+
    (p.preview_digest?'<img src="'+url+'preview" alt="'+esc(kindLabel[item.kind]+'图像结果')+'" '+(item.kind==='compare'?'data-probe-compare':'')+'>':'')+
    '<div class="output-links">'+links+'<button type="button" id="review-button" class="plain">复核记录</button><button type="button" id="replay-button" class="plain">回算核对</button></div>'+
    (latest?'<p class="readout">最近复核 '+esc(decisionText[latest.decision]+' · '+latest.reviewer+' · '+latest.reason)+'</p>':'')+
    '<div id="compare-sample"></div>'+rawDetails(summary);
  $('#review-button').onclick=()=>reviewDialog(item);
  $('#replay-button').onclick=event=>busy(event.currentTarget,async ()=>{
    const finding=await api('/api/results/'+item.id+'/replay',{method:'POST',data:{}});
    $('#compare-sample').innerHTML=statusPanel(finding.valid?'快照回算一致':'回算发现差异','',
      {'数值差异数':finding.differences.length,'图像附件数':finding.images.length})+rawDetails(finding);
  });
  if($('#source-jump'))$('#source-jump').onclick=()=>sourceJump(item);
  if($('#splice-arrival-jump'))$('#splice-arrival-jump').onclick=()=>busy(null,async()=>{
    const r=item.payload.reading, targetScan=r.source_scan || item.scan_id;
    if(targetScan!==store.focus.scan.id) await chooseScan(targetScan);
    showSpot(r.source_pixel,'读签来源 X '+fixed(r.source_pixel.x)+'  Y '+fixed(r.source_pixel.y));
  });
  if($('#splice-jump'))$('#splice-jump').onclick=()=>busy($('#splice-jump'),()=>spliceJunctionJump(item));
  if($('#splice-reselect'))$('#splice-reselect').onclick=()=>busy($('#splice-reselect'),async()=>{
    const station=Number($('#splice-candidate').value);
    const settings=item.payload.settings;
    const data={...settings,window:settings.window,
      first_trace:item.payload.first.trace,second_trace:item.payload.second.trace,junction_seconds:station};
    const record=await api(scanURL('/tools/splice'),{method:'POST',data});
    await refreshFocus({keepTool:true});
    await loadResult(record.id);
    toast('已按所选接点重新拼接');
  });
  const plot=$('#trace-wave');
  if(plot) drawWave(plot,p.samples);
  const comparison=$('[data-probe-compare]');
  if(comparison)comparison.onclick=event=>busy(null,()=>compareAt(item,comparison,event));
}
function drawWave(canvas,samples) {
  const context=canvas.getContext('2d'), w=canvas.width,h=canvas.height;
  const xs=samples.map(row=>row.seconds), ys=samples.filter(row=>row.reliable).map(row=>row.mm);
  const start=xs[0], duration=Math.max(.000001,xs.at(-1)-start),
        min=Math.min(-.6,...ys),max=Math.max(.6,...ys);
  const x=t=>12+(w-24)*(t-start)/duration, y=a=>h-10-(h-20)*(a-min)/(max-min);
  context.fillStyle='#f2eddf';context.fillRect(0,0,w,h);
  context.strokeStyle='#cfcbb9';
  for(let i=0;i<6;i++){const lineX=12+(w-24)*i/5;context.beginPath();context.moveTo(lineX,8);context.lineTo(lineX,h-8);context.stroke();}
  context.beginPath();context.moveTo(0,y(0));context.lineTo(w,y(0));context.stroke();
  context.strokeStyle='#326756';context.lineWidth=2;context.beginPath();
  let prev=false;
  for(const row of samples){
    if(row.reliable){if(prev)context.lineTo(x(row.seconds),y(row.mm));else context.moveTo(x(row.seconds),y(row.mm));}
    prev=row.reliable;
  }
  context.stroke();
}
async function compareAt(item,image,event){
  const box=image.getBoundingClientRect(), plane=item.payload.plane;
  const seconds=plane.time.start+(event.clientX-box.left)/box.width*(plane.time.stop-plane.time.start);
  const mm=plane.amplitude.stop-(event.clientY-box.top)/box.height*(plane.amplitude.stop-plane.amplitude.start);
  const result=await api('/api/results/'+item.id+'/compare-probe',{method:'POST',data:{seconds,mm}});
  const a=result.sources.a,b=result.sources.b;
  $('#compare-sample').innerHTML=statusPanel('原图位置',fixed(result.seconds)+' s · '+fixed(result.mm)+' mm',
    {'原扫 A':fixed(a.pixel.x)+', '+fixed(a.pixel.y),'A 原墨':a.eligible?'可查':'无原扫','原扫 B':fixed(b.pixel.x)+', '+fixed(b.pixel.y),'B 原墨':b.eligible?'可查':'无原扫'});
}
function spliceCandidates(item){
  const rows=item.payload.candidates || [];
  if(!rows.length) return '';
  const chosen=item.payload.junction?.station_seconds;
  const options=rows.map(c=>'<option value="'+c.station_seconds+'"'+(Math.abs(c.station_seconds-chosen)<1e-9?' selected':'')+'>'
    +fixed(c.station_seconds,3)+' s · 错位 '+fixed(c.offset_mm,3)+' mm · 清楚度 '+fixed(c.clarity,3)
    +(c.direction_change_deg==null?'':' · 笔向 '+fixed(c.direction_change_deg,2)+'°')+'</option>').join('');
  return '<div class="splice-pick"><label class="field">可用接点（'+rows.length+' 个，按取舍偏好排序）<select id="splice-candidate">'+options+'</select></label>'
    +'<button type="button" id="splice-reselect" class="plain">用所选接点重新拼接</button></div>';
}
async function spliceJunctionJump(item){
  const station=item.payload.junction.station_seconds;
  const result=await api('/api/results/'+item.id+'/splice-probe',{method:'POST',data:{station_seconds:station}});
  const a=result.sources.a,b=result.sources.b;
  $('#compare-sample').innerHTML=statusPanel('接点台站 '+fixed(result.station_seconds)+' s','',
    {'前一张':a.title,'前一张原像素':fixed(a.pixel.x)+', '+fixed(a.pixel.y),'前一张原墨':a.eligible?'可查':'无原扫（'+a.status+'）',
     '后一张':b.title,'后一张本纸尺 / s':fixed(b.home_seconds),'后一张原像素':fixed(b.pixel.x)+', '+fixed(b.pixel.y),
     '后一张原墨':b.eligible?'可查':'无原扫（'+b.status+'）'})
    +'<button type="button" id="goto-a" class="plain">打开前一张接点</button> '
    +'<button type="button" id="goto-b" class="plain">打开后一张接点</button>';
  $('#goto-a').onclick=()=>busy(null,async()=>{await chooseScan(a.scan); showSpot(a.pixel,'前一张接点 X '+fixed(a.pixel.x)+' Y '+fixed(a.pixel.y));});
  $('#goto-b').onclick=()=>busy(null,async()=>{await chooseScan(b.scan); showSpot(b.pixel,'后一张接点 X '+fixed(b.pixel.x)+' Y '+fixed(b.pixel.y));});
}
function showSpot(pixel,label){
  setLayer('original');
  const cross=$('#selection-overlay');
  cross.innerHTML='<circle cx="'+pixel.x+'" cy="'+pixel.y+'" r="9"/>';
  $('#coordinate').textContent=label;
  $('#image-space').scrollIntoView({block:'nearest',behavior:'smooth'});
}

let editorCallback;
function openEditor(title,html,callback){
  $('#editor-title').textContent=title;
  $('#editor-fields').innerHTML=html;
  $('#editor-status').textContent='';
  editorCallback=callback;
  $('#editor').showModal();
}
function reviewDialog(item){
  openEditor('记录成果复核',
    field('reviewer','复核人','','text','required')+
    select('decision','判定',[['confirmed','确认'],['return','待补'],['unreadable','不可读']],'confirmed')+
    textarea('reason','备注',''),
    async form=>{
      await api('/api/results/'+item.id+'/reviews',{method:'POST',data:argumentsOf(form)});
      await refreshFocus({keepTool:true});
      await loadResult(item.id);
    }
  );
}
function collectionDialog(){
  openEditor('新增馆藏组',field('accession','馆藏登录号','','text','required')+field('name','馆藏名称','','text','required')+
    field('station','台站标记','','text')+textarea('description','调阅说明',''),
    async form=>{
      const collection=await api('/api/collections',{method:'POST',data:argumentsOf(form)});
      await reloadCollection();$('#collection').value=collection.id;await refreshListing();
    });
}
function uploadDialog(){
  if(!store.collections.length){toast('请先创建组或载入练习样',true);return;}
  openEditor('导入馆藏扫描',select('collection','馆藏组',store.collections.map(c=>[c.id,c.accession+' · '+c.name]),$('#collection').value || store.collections[0].id)+
    field('file','原文件','','file','required accept="image/png,image/jpeg,image/tiff,image/webp,.tif,.tiff"')+
    field('title','扫描名称','','text','required')+field('page','页码',1,'number','min="1" required')+
    select('origin','扫描来源',[['scan','馆藏平扫'],['microfilm','缩微胶卷'],['photograph','翻拍'],['digitized_copy','二次数字化'],['synthetic','合成练习']])+
    field('event_date','记录日期','','date')+textarea('note','原件备注',''),
    async form=>{
      const next=await api('/api/scans',{method:'POST',file:new FormData(form)});
      $('#collection').value=next.collection_id;await refreshListing();await chooseScan(next.id);
    });
}
function switchPage(target){
  $$('[data-page]').forEach(button=>{if(button.dataset.page===target)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');});
  $('#reading-page').hidden=target!=='reading';
  $('#library-page').hidden=target!=='library';
  drawLibrary();
}
function drawLibrary(){
  $('#contact-list').innerHTML=store.scans.slice(0,30).map(row=>'<label><input type="checkbox" data-contact="'+row.id+'"><img src="/api/scans/'+row.id+'/thumbnail" alt=""><span>'+esc(row.title)+'</span></label>').join('') || '<p class="empty">先选择有扫描的馆藏组。</p>';
  $('#archive-list').innerHTML=store.focus?.results.map(r=>'<div class="tag-row"><label class="field contained"><input type="checkbox" data-arch="'+r.id+'">'+esc(r.name)+'</label></div>').join('') || '<p class="empty">从左侧选择要归档的扫描。</p>';
}
async function boot(){
  $('#tool-select').innerHTML=opt(optionsOrder,store.tool);
  $('#tool-select').onchange=event=>{store.tool=event.currentTarget.value;cancelPicking();showTool();};
  $('#create-collection').onclick=collectionDialog;
  $('#upload-button').onclick=uploadDialog;
  $('#audit-original').onclick=event=>busy(event.currentTarget, async ()=>{
    const outcome=await api(scanURL('/original-audit'));
    const valid=outcome.original_match && outcome.raster_match && outcome.raster_storage_matches;
    toast(valid?'原文件与标准扫描核对一致':'原件核对需要复查',!valid);
  });
  $('#editor-close').onclick=()=>$('#editor').close();
  $('#editor-form').onsubmit=async event=>{
    event.preventDefault();
    if($('#editor-save').disabled)return;
    $('#editor-save').disabled=true;
    $('#editor-status').textContent='';
    try { await editorCallback(event.currentTarget); $('#editor').close(); }
    catch(error){$('#editor-status').textContent=error.message;}
    finally{$('#editor-save').disabled=false;}
  };
  $('#demo-button').onclick=event=>busy(event.currentTarget,async ()=>{
    const samples=await api('/api/demo',{method:'POST',data:{}});
    await reloadCollection();
    $('#collection').value=samples.collection.id;
    await refreshListing();await chooseScan(samples.files['drum-west.png']);switchPage('reading');toast('合成练习样已载入');
  });
  $('#collection').onchange=()=>busy(null,refreshListing);
  let filterTimer;
  $('#scan-filter').oninput=()=>{clearTimeout(filterTimer);filterTimer=setTimeout(()=>busy(null,refreshListing),160);};
  $$('[data-layer]').forEach(button=>button.onclick=()=>setLayer(button.dataset.layer));
  $$('[data-page]').forEach(button=>button.onclick=()=>switchPage(button.dataset.page));
  $('#zoom-out').onclick=()=>setZoom(store.zoom-.5);
  $('#zoom-in').onclick=()=>setZoom(store.zoom+.5);
  $('#zoom-fit').onclick=()=>setZoom(1);
  $('#contact-submit').onclick=event=>busy(event.currentTarget,async ()=>{
    const id=$('#collection').value||store.focus?.scan.collection_id;
    if(!id)throw Error('请选择一个馆藏组');
    const selected=$$('[data-contact]:checked').map(el=>el.dataset.contact);
    const data=await api('/api/collections/'+id+'/contact',{method:'POST',data:{selected},expect:'blob'});
    saveFile(data,'drumtrace-contact.png');
  });
  $('#archive-submit').onclick=event=>busy(event.currentTarget,async ()=>{
    if(!store.focus)throw Error('请选择扫描');
    const data=await api(scanURL('/archive'),{method:'POST',data:{sources:$('#archive-mode').value,records:$$('[data-arch]:checked').map(el=>el.dataset.arch)},expect:'blob'});
    saveFile(data,'drumtrace-archive.zip');
  });
  $('#chronology-check').onclick=event=>busy(event.currentTarget, async ()=>{
    const id=$('#collection').value||store.focus?.scan.collection_id;
    if(!id)throw Error('请选一个馆藏组');
    const params={start:$('#chronology-start').value.trim(),stop:$('#chronology-stop').value.trim()};
    const url='/api/collections/'+id+'/chronology';
    const report=await api(url,{method:'POST',data:params});
    const destination=$('#chronology-output');
    destination.innerHTML=statusPanel('馆藏绝对时钟覆盖','',{'有时钟的扫描':report.summary.scans_in_window,
      '未知时钟':report.summary.unplaced_scans,'覆盖秒':report.summary.covered_seconds,'需跟进缺段':report.summary.gaps_to_follow})+
      '<button type="button" class="plain" id="chronology-download">下载覆盖图</button>'+rawDetails(report);
    $('#ink-check').onclick=button=>busy(button.currentTarget,async ()=>{
      const ledger='/api/collections/'+id+'/ink-ledger';
      const response=await api(ledger,{method:'POST',data:params});
      $('#ink-coverage').innerHTML=statusPanel('实际描迹原墨覆盖','',{'可读秒':response.summary.readable_seconds,
        '可读原扫':response.summary.readable_scans,'待描扫描':response.summary.waiting_scans,'缺段':response.summary.gaps})+
        '<button type="button" class="plain" id="ink-download">下载原墨清单 CSV</button>'+rawDetails(response);
      $('#ink-download').onclick=event=>busy(event.currentTarget,async ()=>{
        saveFile(await api(ledger+'/csv',{method:'POST',data:params,expect:'blob'}),'drumtrace-ink-ledger.csv');
      });
    });
    $('#chronology-download').onclick=button=>busy(button.currentTarget,async ()=>{
      saveFile(await api(url+'/plot',{method:'POST',data:params,expect:'blob'}),'drumtrace-chronology.png');
    });
  });
  $('#verify-form').onsubmit=event=>{
    event.preventDefault();
    const body=new FormData(event.currentTarget);
    busy(event.submitter,async ()=>{
      const report=await api('/api/archive/verify',{method:'POST',file:body});
      $('#verify-panel').innerHTML=statusPanel(report.valid?'归档完整':'发现归档变动',report.accession,{'检查条目':report.checked,'额外文件':report.extra_files.length})+rawDetails(report);
    });
  };
  prepareViewer();
  try{
    await reloadCollection();await refreshListing();
    $('#connection').innerHTML='<i></i>本地档案库已连接';
    if(store.scans.length)await chooseScan(store.scans[0].id);
  }catch(error){$('#connection').textContent='服务未连接';toast(error.message,true);}
}
boot();
