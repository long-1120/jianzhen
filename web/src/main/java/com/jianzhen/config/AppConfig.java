package com.jianzhen.config;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.http.converter.StringHttpMessageConverter;
import org.springframework.web.client.RestTemplate;

import java.nio.charset.StandardCharsets;

/**
 * 应用基础配置。
 */
@Configuration
public class AppConfig {

    /**
     * 用于访问 AI 推理服务的 RestTemplate。
     * 连接超时 5 秒；读取超时 60 秒（首次推理可能加载模型，耗时较长）。
     */
    @Bean
    public RestTemplate restTemplate() {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(5000);
        factory.setReadTimeout(60000);

        RestTemplate restTemplate = new RestTemplate(factory);
        // 统一以 UTF-8 解析字符串响应，避免推理服务返回的中文出现乱码
        restTemplate.getMessageConverters()
                .add(0, new StringHttpMessageConverter(StandardCharsets.UTF_8));
        return restTemplate;
    }
}
