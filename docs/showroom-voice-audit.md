# 展厅语音审计（修复前行号）

现场只读日志 2026-12-29 09:22–09:32 UTC：设备初始化、英文唤醒后两条异常转写属实。缺少原始 PCM、当时的逐帧方向与睡眠转写，无法区分解码错误、串音和声学增益。下表行号基于修复前 HEAD。

|设计与范围|代码位置|实际行为与风险|旧测试盲区（agent/tests）|
|---|---|---|---|
|#146/147 双语唤醒|slv_client.py:343,693，showroom_director/app.py:362，debug_dashboard.py:2032|同一连接强制单语，持久化和在线切换都会影响唤醒；未显示有效语言|test_asr_wake.py:289 仅看字典和 reconnect 次数，test_console_browser_smoke.py:290 只看乐观 UI|
|main 热词|server/main.py:1546，server/core/v2v.py:178|V1 读显式上下文，Agent 未发，V2 翻译丢字段；auto 没有默认词表|test_asr_context.py:659 从转换之后开始测|
|休眠 VAD|app_base.py:1945,2012–2031，asr_wake.py:248–286|等待 final 也进共享预卷，安静拒绝清空弱首音；超时无诊断；拒识后共享模型未 reset|test_asr_wake.py:49,212,245 直接喂布尔和断言发送次数，缺 PCM 顺序、重连、尾长与跨轮残留|
|睡眠转写|asr_wake.py:290，app_base.py:3595|未命中和冷却无可追溯文本，迟到 final 也能唤醒|test_asr_wake.py:128 直接注入无 EOS final，替换路由和播报|
|否定句和一步指令|asr_wake.py:103–115，app_base.py:3599|可抛弃否定前缀，模糊匹配可携带动作|test_asr_wake.py:24 正例，test_showroom_service.py:242 从 LISTENING 开始|
|方向锁|plugins/doa_lock.py:145–163，app_base.py:897–899|按结果到达取样，零能量用全窗，静音和旁人方向混入；缺锁定和失败日志|test_xvf3800_doa_lock.py:126,237 手动锁向，跳过回溯和 wake|
|方向判断|doa_lock.py:174–190，app_base.py:2213,3281,3434|仅起振检查，过期、不可用、陈旧均放行；被拒帧可能进入下一次预卷；非持续声源分离|同文件:237 手动传回调，未查实际发包|
|增益及能量|audio/xvf3800.py:147–179，mode-b2.yaml:57–88|8 是设备增益上限，0.055 是归一化 PCM RMS；不能由二者推断人声被压低|test_xvf3800_doa_lock.py:64,237 单测寄存器和零 PCM，test_asr_wake.py:400 只覆盖模拟门控|
|#142/147 部署和鉴权|showroom.sh:447，debug_dashboard.py:425,821|新安装生成 key 与免密说明冲突；Origin 仅看 host，控制路由额外接受 X-API-Key|test_showroom_script.py:140 只查保密；test_action_bridge_browser_e2e.py:292 清 key；test_showroom_decoupling_and_auth.py:556 仅异主机|
|#146 输出切换|audio_io.py:975–993|关闭流后延迟打开，队列可能停播或跨采样率|test_audio_output_api.py:220 只查 close|
|#146 持久化|debug_dashboard.py:2124，console.js:1590,1619|失败后相同值可能不重试，UI 忽略失败字段|test_console_browser_smoke.py:290,327 只查成功|
|三槽与浏览器|_browser_helpers.py:29–42，ci.yml:124|导入、启动异常均可跳过|test_dashboard_browser_smoke.py:205，test_action_bridge_browser_e2e.py:290，test_console_browser_smoke.py:71 同时跳过仍可绿|

## 完整文件与用例索引

PR 按三点 diff 比较。#147 含合入的 #146。各列为增删行数，最后一列为基线测试定义行，索引覆盖全部变更文件。未逐条声称所有历史断言都已证明。

583014fe / 95a775dd / 953feb8f / 21e53311

|路径|142|146|147|合计|测试行|
|---|---|---|---|---|---|
|agent/Dockerfile|+1/-1|+10/-7|+10/-7|+11/-8||
|agent/ovs_agent/app_base.py|+259/-23|+150/-61|+171/-75|+416/-84||
|agent/ovs_agent/apps/showroom_director/__init__.py|+12/-0|—|—|+12/-0||
|agent/ovs_agent/apps/showroom_director/app.py|+1038/-0|—|+87/-226|+899/-0||
|agent/ovs_agent/apps/showroom_director/arm_client.py|+715/-0|—|—|+715/-0||
|agent/ovs_agent/apps/showroom_director/catalog.py|+1037/-0|—|—|+1037/-0||
|agent/ovs_agent/apps/showroom_director/config.py|+861/-0|—|+42/-8|+895/-0||
|agent/ovs_agent/apps/showroom_director/config.yaml|+122/-0|—|+14/-17|+119/-0||
|agent/ovs_agent/apps/showroom_director/mode.py|+205/-0|—|+15/-6|+214/-0||
|agent/ovs_agent/apps/showroom_director/reachy_plugin.py|+1057/-0|—|—|+1057/-0||
|agent/ovs_agent/apps/showroom_director/router.py|+1111/-0|—|—|+1111/-0||
|agent/ovs_agent/apps/showroom_director/service.py|+1210/-0|—|+22/-13|+1219/-0||
|agent/ovs_agent/audio/devices.py|+80/-0|—|—|+80/-0||
|agent/ovs_agent/audio/profiles.py|+8/-3|—|—|+8/-3||
|agent/ovs_agent/audio/xvf3800.py|—|+196/-0|+196/-0|+196/-0||
|agent/ovs_agent/audio_io.py|+47/-19|+190/-2|+190/-2|+237/-21||
|agent/ovs_agent/kws/compiler.py|+73/-42|—|—|+73/-42||
|agent/ovs_agent/kws/sherpa_backend.py|—|+4/-0|+4/-0|+4/-0||
|agent/ovs_agent/plugins/audio_api.py|—|+316/-0|+316/-0|+316/-0||
|agent/ovs_agent/plugins/console_host.py|—|+245/-0|+249/-0|+249/-0||
|agent/ovs_agent/plugins/debug_dashboard.py|+329/-28|+179/-12|+124/-26|+429/-30||
|agent/ovs_agent/plugins/doa_lock.py|—|+207/-0|+207/-0|+207/-0||
|agent/ovs_agent/plugins/static/console/console.css|—|+998/-0|+998/-0|+998/-0||
|agent/ovs_agent/plugins/static/console/console.html|—|+362/-0|+362/-0|+362/-0||
|agent/ovs_agent/plugins/static/console/console.js|—|+1765/-0|+1765/-0|+1765/-0||
|agent/ovs_agent/plugins/static/dashboard.css|+133/-0|—|+0/-133|—||
|agent/ovs_agent/plugins/static/dashboard.html|+79/-8|—|+8/-78|+1/-0||
|agent/ovs_agent/plugins/static/dashboard.js|+453/-28|—|+27/-449|+4/-1||
|agent/ovs_agent/plugins/static/extensions/action_bridge/index.js|—|—|+909/-0|+909/-0||
|agent/ovs_agent/plugins/static/extensions/action_bridge/style.css|—|—|+461/-0|+461/-0||
|agent/ovs_agent/wake_sources/asr_wake.py|—|+305/-0|+305/-0|+305/-0||
|agent/ovs_agent/wake_sources/runtime_kws.py|+2/-1|+110/-12|+110/-12|+112/-13||
|agent/tests/_browser_helpers.py|—|+50/-0|+50/-0|+50/-0||
|agent/tests/test_action_bridge_browser_e2e.py|—|—|+392/-0|+392/-0|286|
|agent/tests/test_asr_wake.py|—|+475/-0|+475/-0|+475/-0|24, 49, 128, 159, 212, 245, 274, 289, 426, 462|
|agent/tests/test_audio_auto_hotplug.py|+15/-2|—|—|+15/-2|117, 164, 240, 286, 342, 373, 449, 461, 473|
|agent/tests/test_audio_devices.py|+304/-1|—|—|+304/-1|32, 36, 40, 45, 69, 77, 187, 208, 235, 267, 302, 342|
|agent/tests/test_audio_output_api.py|—|+386/-0|+386/-0|+386/-0|49, 89, 132, 267, 285, 340|
|agent/tests/test_console_browser_smoke.py|—|+382/-0|+382/-0|+382/-0|70, 114, 169, 235, 290, 327|
|agent/tests/test_console_host_and_capabilities.py|—|+316/-0|+319/-0|+319/-0|62, 127, 179, 218, 269|
|agent/tests/test_dashboard_browser_smoke.py|+344/-0|—|+36/-50|+330/-0|278, 298|
|agent/tests/test_debug_dashboard.py|+53/-0|—|—|+53/-0|18, 52|
|agent/tests/test_runtime_kws.py|+115/-0|+241/-0|+241/-0|+356/-0|21, 48, 57, 64, 91, 147, 159, 202, 270, 292, 312, 350, 366, 400, 417, 469, 508, 530, 563, 584, 615, 637|
|agent/tests/test_showroom_catalog.py|+2126/-0|—|—|+2126/-0|235, 304, 340, 443, 541, 684, 726, 760, 807, 851, 924, 979, 1029, 1085, 1114, 1140, 1186, 1245, 1330, 1413, 1434, 1526, 1628, 1716, 1776, 1835, 1865, 1910, 2024, 2068, 2087|
|agent/tests/test_showroom_config.py|+932/-0|—|+164/-58|+1038/-0|72, 82, 97, 123, 273, 354, 371, 407, 462, 533, 677, 740, 828, 927, 1012|
|agent/tests/test_showroom_decoupling_and_auth.py|+894/-0|—|+121/-49|+966/-0|219, 276, 340, 491, 615, 677, 823, 864, 928|
|agent/tests/test_showroom_echo_safety.py|+318/-0|—|—|+318/-0|63, 102, 158, 205, 257|
|agent/tests/test_showroom_echo_tail_regressions.py|+731/-0|—|—|+731/-0|74, 161, 207, 280, 418, 526, 612, 665, 698|
|agent/tests/test_showroom_pr142_regressions.py|+983/-0|—|—|+983/-0|106, 202, 237, 282, 378, 441, 549, 557, 565, 577, 602, 650, 690, 699, 797, 899, 918|
|agent/tests/test_showroom_reachy.py|+1034/-0|—|—|+1034/-0|179, 259, 296, 328, 409, 545, 637, 697, 821, 847, 876, 974|
|agent/tests/test_showroom_round2_regressions.py|+1266/-0|—|+31/-190|+1107/-0|82, 133, 176, 186, 267, 321, 383, 465, 507, 594, 667, 714, 776, 846, 899, 936, 996, 1046|
|agent/tests/test_showroom_router.py|+643/-0|—|—|+643/-0|67, 180, 269, 293, 300, 340, 371, 379, 401, 491, 497, 504, 532, 550, 638|
|agent/tests/test_showroom_script.py|+504/-0|—|—|+504/-0|105, 173, 277, 303, 421|
|agent/tests/test_showroom_service.py|+1842/-0|—|—|+1842/-0|242, 296, 375, 526, 629, 697, 821, 881, 1045, 1132, 1249, 1327, 1427, 1472, 1523, 1603, 1646, 1724, 1797|
|agent/tests/test_xvf3800_doa_lock.py|—|+266/-0|+266/-0|+266/-0|34, 42, 64, 126, 237|
|deploy/docker/Dockerfile.rk.agent|+22/-2|—|—|+22/-2||
|deploy/showroom/.env.example|+114/-0|—|+25/-24|+115/-0||
|deploy/showroom/README.md|+310/-0|—|+11/-19|+302/-0||
|deploy/showroom/docker-compose.j4012.yml|+164/-0|—|+20/-13|+171/-0||
|deploy/showroom/docker-compose.rk3576.yml|+119/-0|—|+16/-11|+124/-0||
|deploy/showroom/mode-a.yaml|+122/-0|—|+14/-17|+119/-0||
|deploy/showroom/mode-b1.yaml|+124/-0|—|+14/-17|+121/-0||
|deploy/showroom/mode-b2.yaml|+132/-0|—|+14/-17|+129/-0||
|deploy/showroom/showroom.sh|+600/-0|—|+59/-14|+645/-0||
|docs/API.md|—|—|+15/-0|—||
|docs/CONFIGURATION.md|—|—|+26/-0|—||
|server/core/api_execution.py|—|—|+14/-4|—||
|server/core/asr_backend.py|—|—|+11/-5|—||
|server/core/asr_context.py|—|—|+604/-0|—||
|server/core/asr_segmenter.py|—|—|+7/-1|—||
|server/core/voxedge_backend_config.py|—|—|+58/-4|—||
|server/main.py|—|—|+394/-41|—||
|server/tests/test_asr_context.py|—|—|+966/-0|—|58, 70, 97, 118, 135, 150, 191, 284, 315, 361, 524, 543, 590, 621, 648, 685, 718, 763, 795, 931|
