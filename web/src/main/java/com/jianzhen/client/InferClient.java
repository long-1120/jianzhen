package com.jianzhen.client;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Component;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;

/**
 * AI 推理服务的 HTTP 客户端。
 * 严格按 docs/api.md 的约定访问 /infer 与 /health。
 */
@Component
public class InferClient {

    private final RestTemplate restTemplate;
    private final String baseUrl;

    public InferClient(RestTemplate restTemplate,
                       @Value("${ai.service.url}") String baseUrl) {
        this.restTemplate = restTemplate;
        this.baseUrl = baseUrl;
    }

    /**
     * 转发单图检测请求，返回推理服务原始 JSON 字符串。
     *
     * @param file 前端上传的图片
     * @return 推理服务返回的原始 JSON
     */
    public String detect(MultipartFile file) throws IOException {
        // 用 ByteArrayResource 匿名子类重写 getFilename，保留原始文件名与扩展名
        ByteArrayResource resource = new ByteArrayResource(file.getBytes()) {
            @Override
            public String getFilename() {
                return file.getOriginalFilename();
            }
        };

        // 字段名必须为 file，与推理服务的接口契约一致
        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", resource);

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        // 不手动设置 Content-Disposition，由 RestTemplate 的表单转换器生成 boundary

        HttpEntity<MultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
        ResponseEntity<String> response =
                restTemplate.postForEntity(baseUrl + "/infer", request, String.class);
        return response.getBody();
    }

    /**
     * 查询推理服务健康状态，返回原始 JSON；服务不可达时返回 null。
     */
    public String health() {
        try {
            return restTemplate.getForObject(baseUrl + "/health", String.class);
        } catch (RestClientException ex) {
            return null;
        }
    }
}
