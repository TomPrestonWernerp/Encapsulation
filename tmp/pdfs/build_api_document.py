"""Build the partner-facing PDF using the supplied reference's tables and code blocks."""
from pathlib import Path
from html import escape
import re
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak, KeepTogether
from reportlab.lib.pagesizes import A4

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output' / 'pdf' / '光量子雷达算法接口对接文档_V2.0.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('CN', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('CNB', 'C:/Windows/Fonts/msyhbd.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('Mono', 'C:/Windows/Fonts/consola.ttf'))
pdfmetrics.registerFontFamily('CN', normal='CN', bold='CNB', italic='CN', boldItalic='CNB')
W, H = A4
WIDTH = W - 112
styles = {
 'title': ParagraphStyle('title', fontName='CNB', fontSize=25, leading=34, spaceAfter=13),
 'h1': ParagraphStyle('h1', fontName='CNB', fontSize=17, leading=25, spaceAfter=12),
 'h2': ParagraphStyle('h2', fontName='CNB', fontSize=13, leading=20, spaceBefore=12, spaceAfter=8, keepWithNext=True),
 'p': ParagraphStyle('p', fontName='CN', fontSize=10.3, leading=17, spaceAfter=7, wordWrap='CJK'),
 'small': ParagraphStyle('small', fontName='CN', fontSize=9, leading=14, spaceAfter=6, wordWrap='CJK', textColor=colors.HexColor('#555555')),
 'cell': ParagraphStyle('cell', fontName='CN', fontSize=9.2, leading=14, wordWrap='CJK'),
 'headcell': ParagraphStyle('headcell', fontName='CN', fontSize=9.5, leading=14, wordWrap='CJK'),
 'code': ParagraphStyle('code', fontName='CN', fontSize=8.8, leading=13.3, wordWrap='CJK'),
}
story=[]

def p(text, style='p'):
    story.append(Paragraph(text, styles[style]))

def heading(text): p(text, 'h2')

def page(title):
    if story: story.append(PageBreak())
    p(title, 'h1')

def table(headers, rows, widths):
    data=[[Paragraph(escape(str(x)), styles['headcell']) for x in headers]]
    data += [[Paragraph(escape(str(x)).replace('\n','<br/>'), styles['cell']) for x in row] for row in rows]
    t=Table(data, colWidths=[WIDTH*x/sum(widths) for x in widths], repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f5f4f2')),
        ('GRID',(0,0),(-1,-1),.45,colors.HexColor('#dedede')),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
    ]))
    story.extend([t,Spacer(1,7)])

def code(text, size=8.8):
    # A paragraph per source line keeps long identifiers from being clipped.
    lines=[]
    style=ParagraphStyle('code-instance', parent=styles['code'], fontSize=size, leading=size*1.5)
    for line in text.strip('\n').splitlines():
        line=line.expandtabs(2)
        segments=re.split(r'("[^"\n]*"|\x27[^\x27\n]*\x27)',line)
        out=''
        for seg in segments:
            color='#568000' if seg.startswith(('"',"'")) else '#343434'
            # CN handles Chinese strings; ASCII uses monospaced face.
            font='CN' if re.search(r'[^\x00-\x7f]',seg) else 'Mono'
            out+=f'<font name="{font}" color="{color}">'+escape(seg).replace(' ','&#160;')+'</font>'
        lines.append(Paragraph(out or '&#160;', style))
    t=Table([[lines]],colWidths=[WIDTH],hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#f5f2f1')),
                          ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
                          ('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9)]))
    story.extend([t,Spacer(1,7)])

# 1
p('光量子雷达算法接口对接', 'title')
p('颗粒物浓度网格化反演服务　V2.0　|　2026年9月4日', 'small')
p('我们提供模型算法计算接口。调用方收齐一个扫描周期的雷达原始信号，连同空气质量和气象数据一次提交；服务返回消光系数、PM2.5和PM10网格结果，供调用方保存、展示或后续使用。')
heading('基本约定')
table(['项目','内容'],[
 ('接口基地址','{BASE_URL}，部署后由服务方提供实际 HTTPS 地址'),
 ('接口版本','/api/v2；UTF-8 编码，JSON字段名区分大小写'),
 ('调用方式','同步请求，计算完成后直接返回结果'),
 ('输入部分','radar、air_quality、weather，共三个部分'),
 ('输出部分','results中按角度返回AlphaArray、PM25Array、PM10Array'),
 ('服务边界','不采集、不调用上游查询、不入库、不缓存零散消息'),
 ('联调条件','地址和固定密钥另行提供；正式计算以模型就绪为前提'),
], [1,3.5])
heading('鉴权方式')
p('业务请求在Header中携带服务方分配的固定密钥。无需生成时间戳、签名或每次刷新Token。优先使用X-API-Key；也支持Authorization: Bearer，两者选择一种即可。')
table(['参数名','类型','是否必填','说明'],[
 ('X-API-Key','String','是','固定密钥；使用Bearer时可不传'),
 ('Content-Type','String','是','JSON请求为application/json；上传文件由客户端生成multipart边界'),
], [1.2,.7,.7,2.6])
code('X-API-Key: YOUR_API_KEY\nContent-Type: application/json')
p('固定密钥是访问凭证，不是内容加密。公网须使用HTTPS；不要将密钥写入URL、日志、前端页面或共享文档。服务器迁移后配置相同密钥，调用方可继续使用；密钥轮换后需同步更新。', 'small')

# 2
page('接口一　模型网格反演接口')
heading('基本信息')
table(['项目','内容'],[
 ('接口地址','{BASE_URL}/api/v2/inversions'),('请求方式','POST'),('内容类型','application/json'),
 ('接口描述','接收同一设备的一个完整PPI周期和两参考站、一个气象站的数据，执行模型反演'),
 ('请求限制','总请求体默认不超过64MB；当前每个服务worker同时处理一个计算请求'),
], [1,3.5])
heading('请求参数')
table(['参数名','类型','是否必填','说明'],[
 ('radar','Object','是','完整周期封装，详见下表'),
 ('air_quality','Array<Object>','是','固定两个参考站，详见第4页'),
 ('weather','Object','是','一个气象站记录，详见第4页'),
], [1,.95,.65,2.5])
heading('radar 周期参数')
table(['参数名','类型','是否必填','说明'],[
 ('complete','Boolean','是','必须为true，表示调用方确认本周期已收齐'),
 ('expected_ray_count','Integer','是','设备/协议确认的周期总射线数，400～2000；必须等于rays实际条数'),
 ('rays','Array<Object>','是','原清单中的雷达射线列表；每条表示一个扫描角度'),
], [1.3,.95,.65,2.2])
heading('周期提交规则')
p('同一PeriodId可能分多条消息到达。调用方应先聚合所有消息、去除重复射线，确认周期完整，再发起一次请求。expected_ray_count是预期总数，不能简单取当前已收条数来宣称完整。')
p('complete和expected_ray_count是接口封装字段，不要求设备原始报文本身已有同名字段。服务不暂存未完成周期，也不提供后续补包接口。一个请求不能混合多个设备或多个PeriodId。')
p('输入射线数不要求等于输出500条。例如原始周期491条时，如覆盖与其他校验条件满足，可提交491条，不要伪造射线补满500条。')

# 3
page('接口一　雷达射线参数')
heading('radar.rays 元素')
table(['参数名','类型','是否必填','说明'],[
 ('LidarSN','String','是','雷达点位/设备标识，必须匹配已部署模型'),
 ('PeriodId','String','是','14位周期起始时间_后缀，例如20250801000501_84；原样保留'),
 ('ScanMode','String','是','固定为PPI'),
 ('HAngle','Number','是','变化的扫描方位角，雷达坐标系，单位°，范围-90～270'),
 ('VAngle','Number','是','固定俯仰角字段，单位°；同周期极差不超过1°'),
 ('Date','String','是','该射线实际采集时间，不要求所有射线相同'),
 ('DistanceArray','Array<Number>','是','距离列表，单位km，250～5000项，严格递增；同周期各射线完全相同'),
 ('ValueArray','Array<Number>','是','与距离逐项对应的RAW原始信号；长度等于DistanceArray，有限非负数'),
 ('ValueArray2','Null','否','原样例可为null；当前单通道算法只接受省略或null'),
], [1.15,1,.65,2.7])
heading('校验规则')
p('HAngle不得重复。扫描应覆盖-90～270°，端部允许5°容差，内部相邻角度缺口不超过3°。以上为本版完整周期防错约束；通过校验不替代设备侧完整性确认。')
p('ValueArray必须小于20,000,000，避免原校正公式奇点；全零RAW、校正后无有效信号、参考站中心有效信号不足时拒绝计算。数组不接收NaN或Infinity。')
heading('距离和角度说明')
p('0814清单给出的RAW距离一般为-0.24～14.73km、间隔0.03km。原算法读取前250门；输入范围和输出坐标不能仅靠裁短数组或改名称混为一谈。部署使用的距离政策及坐标说明见第8页。')
p('原清单对HAngle/VAngle的中文说明与真实样例及算法使用方式不一致。本版按原算法以HAngle作为变化扫描角，VAngle保留为固定角字段，不交换字段。对接前应由设备方核对该口径。', 'small')

# 4
page('接口一　空气质量与气象参数')
heading('air_quality 元素')
table(['参数名','类型','是否必填','说明'],[
 ('AirSN','String','是','参考站编号；两条必须不同，分别映射东阳环保大楼、广厦学院'),
 ('PeriodId','String','是','与雷达周期一致'),('Date','String','是','观测时间，本版匹配周期起始所在分钟'),
 ('AirArray','Array<String>','是','六项污染物名称，不缺项、不重复'),
 ('ValueArray','Array<Number>','是','六项数值，与AirArray一一对应；有限、非负'),
], [1.05,1.1,.65,2.5])
p('污染物：SO2、NO2、O3、PM25（可写PM2.5）、PM10，单位μg/m³；CO单位mg/m³。使用CO*10或CO×10时，传入CO放大10倍的值，服务会先除10。CO三种写法只能选一种。PM2.5不得大于PM10。')
heading('weather 参数')
table(['参数名','类型','是否必填','说明'],[
 ('WeatherSN','String','是','气象站编号，必须匹配部署配置'),
 ('PeriodId','String','是','与雷达周期一致'),('Date','String','是','观测时间，本版匹配周期起始所在分钟'),
 ('WeatherArray','Array<String>','是','六项气象名称，不缺项、不重复'),
 ('ValueArray','Array<Number>','是','六项数值，与WeatherArray一一对应'),
], [1.05,1.1,.65,2.5])
table(['气象字段','单位','数值规则'],[
 ('降水量 / 气压','mm / hPa','降水量≥0；0＜气压≤1200'),
 ('相对湿度 / 风速','% / m/s','湿度0～100；风速≥0'),
 ('风向角度 / 温度','° / °C','风向0～360，表示来向；温度-90～65'),
], [1.6,1,2.7])
p('降水量的统计时段沿用上游观测定义，不擅自换算。当前算法19维特征使用温度、相对湿度、风速、风向；降水量和气压按原输入清单保留，但不参与该版本网络特征。', 'small')

# 5
page('接口一　请求示例')
p('以下JSON仅展示结构：每条距离/信号数组只列出3项，rays仅列1条。实际调用须传完整周期及每条至少250门，不能直接复制此缩略示例发送。示例编号和值不代表真实观测。', 'small')
code('''{
  "radar": {
    "complete": true,
    "expected_ray_count": 500,
    "rays": [{
      "LidarSN": "LIDAR_ID",
      "PeriodId": "20251117010011_84",
      "ScanMode": "PPI",
      "HAngle": -90,
      "VAngle": 90.2,
      "Date": "2025-11-17T01:00:11+08:00",
      "DistanceArray": [0, 0.03012048, 0.06024096],
      "ValueArray": [1200, 1180, 1130],
      "ValueArray2": null
    }]
  },
  "air_quality": [
    {
      "AirSN": "AIR_A_ID", "PeriodId": "20251117010011_84",
      "Date": "2025-11-17T01:00:00+08:00",
      "AirArray": ["SO2", "NO2", "CO*10", "O3", "PM25", "PM10"],
      "ValueArray": [9, 37, 5, 11, 38, 62]
    },
    {
      "AirSN": "AIR_B_ID", "PeriodId": "20251117010011_84",
      "Date": "2025-11-17T01:00:00+08:00",
      "AirArray": ["SO2", "NO2", "CO*10", "O3", "PM25", "PM10"],
      "ValueArray": [10, 30, 6, 15, 42, 67]
    }
  ],
  "weather": {
    "WeatherSN": "WEATHER_ID",
    "PeriodId": "20251117010011_84",
    "Date": "2025-11-17T01:00:00+08:00",
    "WeatherArray": ["降水量", "气压", "相对湿度", "风速", "风向角度", "温度"],
    "ValueArray": [0, 1008, 68, 1.7, 75, 13.2]
  }
}''',8.3)

# 6
page('接口一　响应参数')
heading('成功响应主体')
table(['参数名','类型','说明'],[
 ('request_id','String','本次请求追踪ID，同时在X-Request-ID响应头返回'),
 ('period_id','String','输入的PeriodId，供调用方关联周期'),
 ('lidar_sn','String','输入的雷达标识'),
 ('algorithm','Object','算法模式、模型版本、清单散列及处理政策'),
 ('grid','Object','网格维度、坐标、单位、精度、有效门数'),
 ('results','Array<Object>','500条角度记录；每条含250个距离门的三数组'),
 ('warnings','Array<String>','结果使用说明、质量或距离政策提示'),
 ('processing_ms','Number','本次服务端计算处理耗时，单位ms'),
], [1.05,1,3.1])
heading('results 元素')
table(['参数名','类型','说明'],[
 ('Date','String','周期起始时间，YYYY-MM-DD HH:mm:ss，UTC+8'),
 ('HAngle','Number','当前输出角度，雷达坐标系，单位°'),
 ('DistanceArray','Array<Number>','250个实际输出距离坐标，单位km'),
 ('AlphaArray','Array<Number|null>','消光系数，单位km^-1，250项'),
 ('PM25Array','Array<Number|null>','PM2.5浓度，单位μg/m³，250项'),
 ('PM10Array','Array<Number|null>','PM10浓度，单位μg/m³，250项'),
], [1.05,1.5,2.6])
p('三个结果数组的第i项都对应DistanceArray第i项。null表示遮挡或不可用，不是零浓度；不得删除null导致距离错位，也不得将其当作零参与均值计算。')
p('返回的results与20251117示例的每条数据字段对应。LidarSN和PeriodId在响应外层给出，不逐条重复；需要保存为原样例的顶层数组文件时，只保存results即可。旧输出ValueArray不再代表本版浓度结果。')

# 7
page('接口一　响应示例')
p('成功响应HTTP 200。以下是缩略结构示例，不是真实模型计算结果；实际results为500条，所有距离和结果数组均为250项。', 'small')
code('''{
  "request_id": "request-uuid",
  "period_id": "20251117010011_84",
  "lidar_sn": "LIDAR_ID",
  "algorithm": {
    "engine": "original-04-09",
    "model_id": "MODEL_VERSION",
    "model_type": "pretrain",
    "bundle_sha256": "MODEL_MANIFEST_SHA256",
    "distance_policy": "require_native_grid",
    "output_mask_policy": "restore-corrected-mask-and-invalid-v1"
  },
  "grid": {
    "angle_count": 500, "distance_count": 250,
    "valid_cells": 120000, "input_ray_count": 500,
    "distance_unit": "km", "alpha_unit": "km^-1",
    "pm_unit": "ug/m^3", "angle_coordinate": "radar",
    "yaw_angle": 84, "timezone": "UTC+08:00",
    "pm_decimals": 4, "alpha_decimals": 6
  },
  "results": [{
    "Date": "2025-11-17 01:00:11",
    "HAngle": -90,
    "DistanceArray": [0, 0.03012, 0.060241],
    "AlphaArray": [0.00036, 0.05, null],
    "PM25Array": [0.18, 25, null],
    "PM10Array": [0.3, 41.6667, null]
  }],
  "warnings": ["遮挡或无效位置为null，不代表零浓度"],
  "processing_ms": 1234.56
}''',8.8)
heading('响应使用说明')
p('HTTP状态码表示请求处理状态。本服务不使用附件示例业务的code/msg/data外壳，不应按旧审批接口解析。收到非200状态时请读取error对象，不能继续按results解析。')
p('alpha至少保留6位小数，避免很小的有效值被舍入成0；PM小数位由服务配置决定并在grid中返回。坐标保留6位小数。')

# 8
page('接口一　网格元数据与时间规则')
table(['字段','含义'],[
 ('algorithm.engine / model_id','执行引擎标识 / 已部署模型版本'),
 ('algorithm.model_type','pretrain为统一预训练模型；rl为区域模型模式'),
 ('algorithm.bundle_sha256','模型清单SHA256，用于追溯运行版本'),
 ('algorithm.distance_policy','距离处理政策，详见本页下方'),
 ('algorithm.output_mask_policy','输出无效门政策标识，三数组同步掩码'),
 ('grid.angle_count / distance_count','输出角度数500 / 每角度距离门数250'),
 ('grid.valid_cells / input_ray_count','有效网格门数 / 输入射线数'),
 ('grid.distance_unit / alpha_unit / pm_unit','km / km^-1 / ug/m^3'),
 ('grid.angle_coordinate / yaw_angle','radar为雷达坐标；偏航角单位°'),
 ('grid.timezone / pm_decimals / alpha_decimals','时间基准UTC+08:00 / PM小数位 / 消光系数小数位'),
], [2.3,2.8])
heading('时间对齐')
p('三部分PeriodId必须一致。本版要求空气质量和气象Date匹配PeriodId起始所在分钟，例如20251117010011_84对应01:00分钟，而不是扫描结束分钟。此规则不等于允许把小时观测改写为分钟观测。')
p('支持ISO日期时间，带时区会转换到UTC+8，无时区按UTC+8；兼容RAW的2025/8/1 0:05:01。射线Date允许在周期起始前60秒至后30分钟。仅小时Date不接收；如上游仍只有小时数据，需双方另定对齐政策。')
heading('坐标和距离政策')
p('HAngle为雷达角；地理方位角=(HAngle+yaw_angle)%360。原网格保留-90°和270°两个端点。250门输出不表示可以将任意RAW前250门直接标成0～7.5km。')
p('<b>require_native_grid</b>：输入前250门必须与linspace(0,7.5,250)一致，容差0.00005km；不一致返回422，不静默插值。')
p('<b>legacy_first_250_mixed_axes</b>：仅在算法方确认后使用，保留原04/09混合距离口径，响应携带警告；不可据此宣称统一距离轴。实际政策由服务方部署时告知，调用方不可指定。')

# 9
page('接口一　调用示例')
heading('cURL')
p('request.json须包含完整且真实的三部分数据。BASE_URL和API_KEY由运行环境提供；不要硬编码真实密钥。', 'small')
code('''curl --fail-with-body --max-time 300 \\
  "$BASE_URL/api/v2/inversions" \\
  -H "X-API-Key: $API_KEY" \\
  -H "Content-Type: application/json" \\
  --data-binary @request.json \\
  -o response.json''')
heading('Java 标准HTTP客户端')
p('JDK 11及以上，无需额外HTTP依赖。示例读取完整request.json，设置连接和请求超时，检查HTTP状态码后保存响应。', 'small')
code('''import java.net.URI;
import java.net.http.*;
import java.nio.file.*;
import java.time.Duration;
import java.nio.charset.StandardCharsets;

public class InvokeInversion {
  public static void main(String[] args) throws Exception {
    String base = System.getenv("BASE_URL");
    String key = System.getenv("API_KEY");
    if (base == null || key == null) {
      throw new IllegalStateException("Set BASE_URL and API_KEY");
    }
    HttpClient client = HttpClient.newBuilder()
        .connectTimeout(Duration.ofSeconds(10)).build();
    HttpRequest request = HttpRequest.newBuilder()
        .uri(URI.create(base + "/api/v2/inversions"))
        .timeout(Duration.ofSeconds(300))
        .header("X-API-Key", key)
        .header("Content-Type", "application/json")
        .POST(HttpRequest.BodyPublishers.ofFile(
            Path.of("request.json"))).build();
    HttpResponse<String> response = client.send(request,
        HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    if (response.statusCode() != 200) {
      throw new IllegalStateException("HTTP " + response.statusCode()
          + " " + response.body());
    }
    Files.writeString(Path.of("response.json"), response.body(),
        StandardCharsets.UTF_8);
  }
}''',8.5)

# 10
page('接口二　三个JSON文件上传反演')
heading('基本信息')
table(['项目','内容'],[
 ('接口地址','{BASE_URL}/api/v2/inversions/files'),('请求方式','POST'),
 ('内容类型','multipart/form-data'),('鉴权','与接口一相同，X-API-Key固定密钥'),
 ('接口描述','与接口一相同的计算及响应合同，改为三个UTF-8 JSON文件上传'),
], [1,3.5])
heading('请求参数')
table(['参数名','类型','是否必填','说明'],[
 ('radar_file','File','是','JSON对象，包含complete、expected_ray_count、rays；不是裸射线数组'),
 ('air_quality_file','File','是','JSON数组，包含两个参考站空气质量记录'),
 ('weather_file','File','是','JSON对象，包含一个气象站记录；不是单元素数组'),
], [1.2,.55,.65,2.7])
p('三个文件总请求体默认不超过64MB。仅接收JSON，不接收ZIP、Excel、PDF、RAW文件路径或模型权重。字段内容、周期、时间及数组校验与接口一完全相同。')
heading('请求示例')
code('''curl --fail-with-body --max-time 300 \\
  "$BASE_URL/api/v2/inversions/files" \\
  -H "X-API-Key: $API_KEY" \\
  -F "radar_file=@radar_cycle.json" \\
  -F "air_quality_file=@air_quality.json" \\
  -F "weather_file=@weather.json" \\
  -o response.json''')
p('不要手动填写multipart的boundary，交由HTTP客户端生成。上传成功并完成计算后响应与接口一一致；缺模型或输入无效时返回对应错误，不产生占位浓度。')
heading('响应参数与响应示例')
p('参见第6～8页。该接口不是文件入库接口，不返回文件ID或异步任务ID；返回的是计算完成的三数组网格结果。')

# 11
page('接口三　输入校验与就绪检查')
heading('输入合同校验')
table(['项目','内容'],[
 ('接口地址','{BASE_URL}/api/v2/validate'),('请求方式 / 内容类型','POST / application/json'),
 ('请求参数','与接口一相同的三个部分；必须携带固定密钥'),
 ('接口描述','仅校验业务结构和周期约束，不计算、不返回浓度；可在模型待部署时先联调'),
], [1.2,3.3])
code('''curl --fail-with-body "$BASE_URL/api/v2/validate" \\
  -H "X-API-Key: $API_KEY" \\
  -H "Content-Type: application/json" \\
  --data-binary @request.json''')
heading('成功响应示例')
code('''{
  "valid": true,
  "model_ready": false,
  "period_id": "20251117010011_84",
  "ray_count": 500,
  "note": "仅检查输入合同，不计算、不检查模型相关设备映射、不返回浓度数据"
}''')
p('valid=true只代表合同校验通过，不证明设备全部消息已发齐；设备编号映射、部署距离政策及信号可计算性仍由正式计算接口检查。model_ready=false时不能发起成功的模型计算。')
heading('服务就绪检查')
table(['方法和路径','鉴权','返回说明'],[
 ('GET /health','否','200表示进程存活，响应含status和version'),
 ('GET /ready','否','200且status=ready表示模型可加载；503为未就绪'),
 ('GET /api/v2/model/status','是','返回ready、model_id、reason、required_assets，供联调排查'),
], [1.8,.5,2.8])
p('建议联调顺序：确认地址/密钥 → 调用validate检查真实输入 → 确认ready为200 → 请求inversions → 核对三数组与原样例。启用在线文档时可在/docs查看完整OpenAPI结构。')

# 12
page('异常响应与后续需求变更说明')
heading('失败响应')
code('''{
  "error": {
    "code": "MODEL_NOT_READY",
    "message": "缺少或不兼容的模型包，不能进行真实模型计算",
    "request_id": "request-uuid",
    "details": null
  }
}''')
table(['HTTP','业务错误码','处理建议'],[
 ('400','INVALID_JSON /\nINVALID_CONTENT_LENGTH','修复JSON、重复键、非有限值或长度头'),
 ('401','AUTHENTICATION_ERROR','补充或修正固定密钥'),
 ('410','API_VERSION_RETIRED','旧/api/v1入口停用，改用v2'),
 ('413','REQUEST_TOO_LARGE','降低请求体大小，勿拆散周期盲目提交'),
 ('422','VALIDATION_ERROR /\nINPUT_CONTRACT_ERROR','修复字段、时间、周期、设备/站点或距离'),
 ('429','BUSY','读取Retry-After并退避重试，当前建议5秒'),
 ('503','MODEL_NOT_READY','等待服务方完成模型部署或恢复'),
 ('500','COMPUTATION_FAILED','保留request_id并联系服务方排查'),
], [.4,2.1,2.4])
p('error.details为null或校验详情数组（loc、message、type）。不要对401/422无条件重试。建议客户端先设置300秒计算超时，后续按实测调整；客户端超时不保证服务器计算已停止。重复请求会重新计算，服务不提供历史结果查询或持久化幂等。', 'small')
heading('相对0814清单的本版调整')
table(['原清单或旧约定','当前对接约定'],[
 ('三个独立数据部分','保留雷达、空气质量、气象三部分；增加周期完整性封装'),
 ('空气质量单对象；气象单元素数组','空气质量为两站数组；气象为一个对象，不猜测站点编号'),
 ('小时示例Date，PeriodId同化','采用分钟数据对齐；本版以周期起始分钟为工程约定'),
 ('ValueArray输出一种颗粒物浓度','改为AlphaArray、PM25Array、PM10Array三数组，保留null'),
 ('径向数据分批到达','调用方按PeriodId收齐后一次请求；服务只计算并返回结果'),
], [1.8,3.3])

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('CN',7.5)
    canvas.setFillColor(colors.HexColor('#888888'))
    canvas.drawString(28,24,'光量子雷达算法接口对接　V2.0')
    canvas.drawRightString(W-28,24,str(doc.page))
    canvas.restoreState()

doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=56,leftMargin=56,topMargin=48,bottomMargin=48,
                      title='光量子雷达算法接口对接文档 V2.0',author='接口服务方',pageCompression=1)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
