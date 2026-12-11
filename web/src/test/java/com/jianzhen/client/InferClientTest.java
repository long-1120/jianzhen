package com.jianzhen.client;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.HttpStatusCodeException;
import org.springframework.web.client.RestTemplate;

import java.net.ConnectException;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.hamcrest.Matchers.containsString;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.content;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withException;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withStatus;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

/**
 * InferClient 的行为约定：字段名必须是 file、原始文件名要保留、健康检查不可达时返回 null。
 *
 * 这些都是 docs/api.md 里的隐性契约——Python 侧按字段名 file 取文件，
 * 一旦这里改了字段名或丢了扩展名，推理服务会直接返回 400，而且没人会立刻发现。
 */
class InferClientTest {

    private static final String BASE = "http://ai-service:8001";

    private RestTemplate restTemplate;
    private MockRestServiceServer server;
    private InferClient client;

    @BeforeEach
    void setUp() {
        restTemplate = new RestTemplate();
        server = MockRestServiceServer.bindTo(restTemplate).build();
        client = new InferClient(restTemplate, BASE);
    }

    private static MockMultipartFile image() {
        return new MockMultipartFile("file", "photo.jpg", "image/jpeg", new byte[]{1, 2, 3});
    }

    @Test
    void detect_posts_multipart_with_field_name_and_original_filename() throws Exception {
        server.expect(requestTo(BASE + "/infer"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(content().contentTypeCompatibleWith(MediaType.MULTIPART_FORM_DATA))
                // 字段名 file 与原始文件名（推理服务靠扩展名判断格式）都必须原样带上
                .andExpect(content().string(containsString("name=\"file\"")))
                .andExpect(content().string(containsString("photo.jpg")))
                .andRespond(withSuccess("{\"verdict\":\"fake\"}", MediaType.APPLICATION_JSON));

        String body = client.detect(image());

        assertThat(body).contains("\"verdict\":\"fake\"");
        server.verify();
    }

    @Test
    void detect_returns_response_body_untouched() throws Exception {
        String payload = "{\"verdict\":\"real\",\"confidence\":0.91,\"images\":{}}";
        server.expect(requestTo(BASE + "/infer"))
                .andRespond(withSuccess(payload, MediaType.APPLICATION_JSON));

        assertThat(client.detect(image())).isEqualTo(payload);
    }

    @Test
    void detect_propagates_error_status_for_controller_to_passthrough() {
        server.expect(requestTo(BASE + "/infer"))
                .andRespond(withStatus(HttpStatus.BAD_REQUEST)
                        .contentType(MediaType.APPLICATION_JSON)
                        .body("{\"detail\":\"不支持的图片格式\"}"));

        assertThatThrownBy(() -> client.detect(image()))
                .isInstanceOf(HttpStatusCodeException.class)
                .satisfies(ex -> {
                    HttpStatusCodeException http = (HttpStatusCodeException) ex;
                    assertThat(http.getStatusCode()).isEqualTo(HttpStatus.BAD_REQUEST);
                    assertThat(http.getResponseBodyAsString()).contains("不支持的图片格式");
                });
    }

    @Test
    void health_returns_body_when_service_is_up() {
        server.expect(requestTo(BASE + "/health"))
                .andExpect(method(HttpMethod.GET))
                .andRespond(withSuccess("{\"status\":\"ok\",\"mode\":\"real\"}", MediaType.APPLICATION_JSON));

        assertThat(client.health()).contains("\"mode\":\"real\"");
    }

    @Test
    void health_returns_null_when_service_is_unreachable() {
        server.expect(requestTo(BASE + "/health"))
                .andRespond(withException(new ConnectException("connection refused")));

        // 不可达不是异常：页面要能显示"AI 服务未启动"，而不是 500
        assertThat(client.health()).isNull();
    }
}
